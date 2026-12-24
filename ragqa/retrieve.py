"""Retrievers.

The retrieval unit is a chunk; the evaluation unit is the source passage, because
the gold label in both datasets is a passage, not a chunk. Chunk scores are therefore
aggregated to their passage with a max, which is the standard "best passage match"
rule and is the honest one here: a passage is retrieved when any of its chunks is.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .index import LexicalIndex


@dataclass
class Hit:
    doc_id: str
    chunk_id: str
    text: str
    score: float
    title: str = ""


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...

    def rank_docs(self, query: str, k: int = 10) -> list[str]: ...


class LexicalRetriever:
    """BM25 or TF-IDF over chunks, aggregated to passages."""

    def __init__(self, index: LexicalIndex, titles: dict[str, str] | None = None):
        self.index = index
        self.titles = titles or {}
        # chunk -> passage position, for the max-aggregation step
        doc_order = {d: i for i, d in enumerate(dict.fromkeys(index.doc_ids))}
        self.doc_ids = list(doc_order.keys())
        self.chunk_doc = np.array([doc_order[d] for d in index.doc_ids], dtype=np.int32)

    def doc_scores(self, query: str) -> np.ndarray:
        chunk_scores = self.index.scores(query)
        out = np.full(len(self.doc_ids), -np.inf, dtype=np.float32)
        np.maximum.at(out, self.chunk_doc, chunk_scores)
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
        chunk_scores = self.index.scores(query)
        if k >= len(chunk_scores):
            order = np.argsort(-chunk_scores)
        else:
            top = np.argpartition(-chunk_scores, k * 4)[: k * 4]
            order = top[np.argsort(-chunk_scores[top])]
        hits: list[Hit] = []
        seen: set[str] = set()
        for i in order:
            doc_id = self.index.doc_ids[i]
            if doc_id in seen:  # one chunk per passage keeps the answer readable
                continue
            seen.add(doc_id)
            hits.append(
                Hit(
                    doc_id=doc_id,
                    chunk_id=self.index.chunk_ids[i],
                    text=self.index.texts[i],
                    score=float(chunk_scores[i]),
                    title=self.titles.get(doc_id, ""),
                )
            )
            if len(hits) >= k:
                break
        return hits


class HybridRetriever:
    """Reciprocal rank fusion of a lexical retriever and a dense one.

    RRF is used instead of score blending because BM25 scores and cosine
    similarities are not on the same scale and do not need to be.
    """

    def __init__(self, lexical: Retriever, dense: Retriever, k_rrf: int = 60):
        self.lexical = lexical
        self.dense = dense
        self.k_rrf = k_rrf

    def _fuse(self, rankings: list[list[str]]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.k_rrf + rank)
        return scores

    def rank_docs(self, query: str, k: int = 10) -> list[str]:
        fused = self._fuse([self.lexical.rank_docs(query, k), self.dense.rank_docs(query, k)])
        return [d for d, _ in sorted(fused.items(), key=lambda kv: -kv[1])][:k]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        lexical_hits = self.lexical.search(query, k)
        dense_hits = self.dense.search(query, k)
        by_doc = {h.doc_id: h for h in lexical_hits + dense_hits}
        fused = self._fuse(
            [
                [h.doc_id for h in lexical_hits],
                [h.doc_id for h in dense_hits],
            ]
        )
        out: list[Hit] = []
        for doc_id, score in sorted(fused.items(), key=lambda kv: -kv[1])[:k]:
            hit = by_doc[doc_id]
            out.append(Hit(hit.doc_id, hit.chunk_id, hit.text, score, hit.title))
        return out
