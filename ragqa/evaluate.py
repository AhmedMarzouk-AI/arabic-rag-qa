"""Retrieval evaluation: recall@k, MRR, and answer-in-context.

Metrics are computed at passage level, because a passage is what the gold label
identifies. ``answer_in_context`` is the RAG-specific one: the share of questions
whose gold answer string appears in the text that was actually handed to the
generator. A retriever can rank the right passage tenth and still be useless to a
reader given the top three, so both numbers are reported.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .arabic import normalize
from .data import Query
from .retrieve import Retriever


@dataclass
class Metrics:
    n: int
    recall_at: dict[int, float]
    mrr_at_10: float
    answer_in_context: float
    answer_in_context_k: int
    seconds: float

    def as_dict(self) -> dict:
        return {
            "queries": self.n,
            "recall_at": {str(k): round(v, 4) for k, v in self.recall_at.items()},
            "mrr_at_10": round(self.mrr_at_10, 4),
            f"answer_in_context_at_{self.answer_in_context_k}": round(self.answer_in_context, 4),
            "seconds": round(self.seconds, 2),
        }


def evaluate(
    retriever: Retriever,
    queries: list[Query],
    *,
    ks: tuple[int, ...] = (1, 3, 5, 10),
    answer_k: int = 5,
) -> Metrics:
    max_k = max(ks)
    hits_at = {k: 0 for k in ks}
    reciprocal: list[float] = []
    answer_hits = 0
    counted = 0

    started = time.perf_counter()
    for q in queries:
        ranked = retriever.rank_docs(q.question, max_k)
        try:
            rank = ranked.index(q.gold_doc_id) + 1
        except ValueError:
            rank = None
        for k in ks:
            if rank is not None and rank <= k:
                hits_at[k] += 1
        reciprocal.append(1.0 / rank if rank else 0.0)

        if q.answer:
            counted += 1
            context = normalize(" ".join(h.text for h in retriever.search(q.question, answer_k)))
            if normalize(q.answer) and normalize(q.answer) in context:
                answer_hits += 1
    elapsed = time.perf_counter() - started

    n = len(queries)
    return Metrics(
        n=n,
        recall_at={k: hits_at[k] / n if n else 0.0 for k in ks},
        mrr_at_10=float(np.mean(reciprocal)) if reciprocal else 0.0,
        answer_in_context=(answer_hits / counted) if counted else 0.0,
        answer_in_context_k=answer_k,
        seconds=elapsed,
    )


def bootstrap_ci(values: list[float], *, n_boot: int = 1000, seed: int = 13) -> tuple[float, float]:
    """95% bootstrap interval, so a difference between two runs can be read honestly."""
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    means = np.empty(n_boot)
    n = len(arr)
    for i in range(n_boot):
        means[i] = arr[rng.integers(0, n, n)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
