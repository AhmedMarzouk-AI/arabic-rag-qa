"""Lexical indexes: Okapi BM25 and a TF-IDF cosine baseline.

Both are built on a scipy sparse term-document matrix and both are persisted to
disk, so an index is built once and queried many times. The scoring loops are
written against the CSC arrays directly: on one vCPU, a Python loop over query
terms with numpy slicing is about twenty times faster than a generic sparse
matmul per query, and the whole evaluation set runs in seconds.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .arabic import tokenize


@dataclass
class LexicalIndex:
    chunk_ids: list[str]
    doc_ids: list[str]
    texts: list[str]
    vocab: dict[str, int]
    matrix: sp.csr_matrix  # terms x chunks (row = term, so a term's postings are one slice)
    idf: np.ndarray
    doc_len: np.ndarray
    col_norm: np.ndarray
    avg_len: float
    normalize_text: bool = True
    stem_tokens: bool = True
    weighting: str = "bm25"
    k1: float = 1.2
    b: float = 0.75
    meta: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- building
    @classmethod
    def build(
        cls,
        chunk_ids: list[str],
        doc_ids: list[str],
        texts: list[str],
        *,
        normalize_text: bool = True,
        stem_tokens: bool = True,
        weighting: str = "bm25",
        k1: float = 1.2,
        b: float = 0.75,
    ) -> LexicalIndex:
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        vals: list[int] = []
        doc_len = np.zeros(len(texts), dtype=np.float32)

        for j, text in enumerate(texts):
            tokens = tokenize(text, normalize_text=normalize_text, stem_tokens=stem_tokens)
            doc_len[j] = len(tokens)
            counts: dict[int, int] = {}
            for tok in tokens:
                tid = vocab.get(tok)
                if tid is None:
                    tid = len(vocab)
                    vocab[tok] = tid
                counts[tid] = counts.get(tid, 0) + 1
            for tid, c in counts.items():
                rows.append(tid)
                cols.append(j)
                vals.append(c)

        n_terms = len(vocab)
        n_docs = len(texts)
        matrix = sp.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (np.asarray(rows), np.asarray(cols))),
            shape=(n_terms, n_docs),
        )
        df = np.asarray((matrix > 0).sum(axis=1)).ravel()
        # Smoothed inverse document frequency, the Lucene form.
        idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        avg_len = float(doc_len.mean()) if n_docs else 0.0
        # Column (chunk) norms of the tf-idf matrix, needed by the cosine baseline.
        weighted = matrix.multiply(idf[:, None]).tocsr()
        col_norm = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=0)).ravel()).astype(np.float32)
        return cls(
            chunk_ids=list(chunk_ids),
            doc_ids=list(doc_ids),
            texts=list(texts),
            vocab=vocab,
            matrix=matrix,
            idf=idf,
            doc_len=doc_len,
            col_norm=col_norm,
            avg_len=avg_len,
            normalize_text=normalize_text,
            stem_tokens=stem_tokens,
            weighting=weighting,
            k1=k1,
            b=b,
        )

    # ---------------------------------------------------------------- scoring
    def query_tokens(self, query: str) -> list[str]:
        return tokenize(query, normalize_text=self.normalize_text, stem_tokens=self.stem_tokens)

    def scores(self, query: str) -> np.ndarray:
        """Score every chunk against a query string."""
        tokens = self.query_tokens(query)
        out = np.zeros(self.matrix.shape[1], dtype=np.float32)
        if not tokens:
            return out
        indptr, indices, data = self.matrix.indptr, self.matrix.indices, self.matrix.data
        idf = self.idf
        if self.weighting == "bm25":
            k1, b = self.k1, self.b
            norm = k1 * (1.0 - b + b * self.doc_len / (self.avg_len or 1.0))
            for tok in tokens:
                j = self.vocab.get(tok)
                if j is None:
                    continue
                s, e = indptr[j], indptr[j + 1]
                docs = indices[s:e]
                tf = data[s:e]
                out[docs] += idf[j] * (tf * (k1 + 1.0)) / (tf + norm[docs])
        elif self.weighting == "tfidf":
            # Cosine over l2-normalised tf-idf columns; queries are binary-weighted.
            q_norm = 0.0
            seen: dict[int, float] = {}
            for tok in tokens:
                j = self.vocab.get(tok)
                if j is None:
                    continue
                seen[j] = seen.get(j, 0.0) + 1.0
            for j, qtf in seen.items():
                w = (1.0 + np.log(qtf)) * idf[j]
                q_norm += w * w
                s, e = indptr[j], indptr[j + 1]
                docs = indices[s:e]
                tf = data[s:e]
                out[docs] += w * (tf * idf[j]) / np.maximum(self.col_norm[docs], 1e-6)
            if q_norm > 0:
                out /= np.sqrt(q_norm)
        else:  # pragma: no cover - guarded by the CLI
            raise ValueError(f"unknown weighting {self.weighting!r}")
        return out

    # ------------------------------------------------------------- persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        sp.save_npz(d / "matrix.npz", self.matrix)
        np.save(d / "idf.npy", self.idf)
        np.save(d / "doc_len.npy", self.doc_len)
        np.save(d / "col_norm.npy", self.col_norm)
        (d / "chunks.jsonl").write_text(
            "\n".join(
                json.dumps({"chunk_id": c, "doc_id": g, "text": t}, ensure_ascii=False)
                for c, g, t in zip(self.chunk_ids, self.doc_ids, self.texts, strict=False)
            ),
            encoding="utf-8",
        )
        (d / "index.json").write_text(
            json.dumps(
                {
                    "vocab": self.vocab,
                    "avg_len": self.avg_len,
                    "normalize_text": self.normalize_text,
                    "stem_tokens": self.stem_tokens,
                    "weighting": self.weighting,
                    "k1": self.k1,
                    "b": self.b,
                    "meta": self.meta,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> LexicalIndex:
        d = Path(directory)
        cfg = json.loads((d / "index.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        return cls(
            chunk_ids=[r["chunk_id"] for r in rows],
            doc_ids=[r["doc_id"] for r in rows],
            texts=[r["text"] for r in rows],
            vocab=cfg["vocab"],
            matrix=sp.load_npz(d / "matrix.npz").tocsr(),
            idf=np.load(d / "idf.npy"),
            doc_len=np.load(d / "doc_len.npy"),
            col_norm=np.load(d / "col_norm.npy"),
            avg_len=cfg["avg_len"],
            normalize_text=cfg["normalize_text"],
            stem_tokens=cfg["stem_tokens"],
            weighting=cfg["weighting"],
            k1=cfg["k1"],
            b=cfg["b"],
            meta=cfg.get("meta", {}),
        )
