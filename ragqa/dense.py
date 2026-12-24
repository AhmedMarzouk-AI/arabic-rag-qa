"""Dense retrieval with a static multilingual embedding model.

A static embedder (model2vec / potion family) turns a chunk into one vector by
looking up pre-trained token vectors and pooling them: no transformer forward pass,
so on one vCPU it is roughly two orders of magnitude cheaper than a sentence
transformer of the same size, and it needs no torch. That is the only dense option
that fits this machine, and section 5 of the README says so plainly.

If ``model2vec`` is not installed, the rest of the package still works; the dense
and hybrid rows simply do not appear in the results.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .retrieve import Hit

DEFAULT_MODEL = "minishlab/blink-multilingual-64M-int8"


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


@dataclass
class DenseIndex:
    chunk_ids: list[str]
    doc_ids: list[str]
    texts: list[str]
    embeddings: np.ndarray  # chunks x dim, l2-normalised
    model_name: str
    encode_seconds: float
    meta: dict | None = None

    @classmethod
    def build(cls, chunk_ids, doc_ids, texts, *, model_name: str = DEFAULT_MODEL) -> DenseIndex:
        from model2vec import StaticModel  # optional dependency

        model = StaticModel.from_pretrained(model_name)
        t0 = time.perf_counter()
        vectors = model.encode(list(texts), batch_size=64, show_progress_bar=False)
        elapsed = time.perf_counter() - t0
        return cls(
            chunk_ids=list(chunk_ids),
            doc_ids=list(doc_ids),
            texts=list(texts),
            embeddings=_normalise(np.asarray(vectors, dtype=np.float32)),
            model_name=model_name,
            encode_seconds=elapsed,
        )

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "embeddings.npy", self.embeddings)
        (d / "chunks.jsonl").write_text(
            "\n".join(
                json.dumps({"chunk_id": c, "doc_id": g, "text": t}, ensure_ascii=False)
                for c, g, t in zip(self.chunk_ids, self.doc_ids, self.texts, strict=False)
            ),
            encoding="utf-8",
        )
        (d / "index.json").write_text(
            json.dumps({"model": self.model_name, "encode_seconds": self.encode_seconds, "meta": self.meta or {}}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> DenseIndex:
        d = Path(directory)
        cfg = json.loads((d / "index.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        return cls(
            chunk_ids=[r["chunk_id"] for r in rows],
            doc_ids=[r["doc_id"] for r in rows],
            texts=[r["text"] for r in rows],
            embeddings=np.load(d / "embeddings.npy"),
            model_name=cfg["model"],
            encode_seconds=cfg.get("encode_seconds", 0.0),
            meta=cfg.get("meta", {}),
        )


class DenseRetriever:
    """Cosine similarity over static embeddings, aggregated to passages."""

    def __init__(self, index: DenseIndex, titles: dict[str, str] | None = None, model=None):
        self.index = index
        self.titles = titles or {}
        doc_order = {d: i for i, d in enumerate(dict.fromkeys(index.doc_ids))}
        self.doc_ids = list(doc_order.keys())
        self.chunk_doc = np.array([doc_order[d] for d in index.doc_ids], dtype=np.int32)
        self._model = model

    @property
    def model(self):
        if self._model is None:
            from model2vec import StaticModel

            self._model = StaticModel.from_pretrained(self.index.model_name)
        return self._model

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.asarray(self.model.encode([query], show_progress_bar=False), dtype=np.float32)[0]
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def doc_scores(self, query: str) -> np.ndarray:
        sims = self.index.embeddings @ self.embed_query(query)
        out = np.full(len(self.doc_ids), -np.inf, dtype=np.float32)
        np.maximum.at(out, self.chunk_doc, sims)
        out[np.isinf(out)] = -1.0
        return out

    def rank_docs(self, query: str, k: int = 10) -> list[str]:
        scores = self.doc_scores(query)
        if k >= len(scores):
            order = np.argsort(-scores)
        else:
            top = np.argpartition(-scores, k)[:k]
            order = top[np.argsort(-scores[top])]
        return [self.doc_ids[i] for i in order[:k]]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        sims = self.index.embeddings @ self.embed_query(query)
        if k >= len(sims):
            order = np.argsort(-sims)
        else:
            top = np.argpartition(-sims, k * 4)[: k * 4]
            order = top[np.argsort(-sims[top])]
        hits: list[Hit] = []
        seen: set[str] = set()
        for i in order:
            doc_id = self.index.doc_ids[i]
            if doc_id in seen:
                continue
            seen.add(doc_id)
            hits.append(
                Hit(
                    doc_id=doc_id,
                    chunk_id=self.index.chunk_ids[i],
                    text=self.index.texts[i],
                    score=float(sims[i]),
                    title=self.titles.get(doc_id, ""),
                )
            )
            if len(hits) >= k:
                break
        return hits
