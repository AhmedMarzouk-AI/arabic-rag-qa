#!/usr/bin/env python3
"""Build the dense index and add the dense and hybrid rows to results/metrics.json.

Kept separate from run_eval.py because encoding a corpus with a static embedding
model is the one slow step, and separating it means the lexical ablation can be
re-run in half a minute.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragqa.chunking import chunk_text  # noqa: E402
from ragqa.data import read_corpus, read_queries  # noqa: E402
from ragqa.dense import DenseIndex, DenseRetriever  # noqa: E402
from ragqa.evaluate import evaluate  # noqa: E402
from ragqa.index import LexicalIndex  # noqa: E402
from ragqa.retrieve import HybridRetriever, LexicalRetriever  # noqa: E402


def main() -> int:
    metrics_path = ROOT / "results" / "metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))

    docs = read_corpus(ROOT / "data" / "processed" / "corpus.jsonl")
    titles = {d.doc_id: d.title for d in docs}
    chunk_ids, doc_ids, texts = [], [], []
    for doc in docs:
        for ch in chunk_text(doc.text, doc_id=doc.doc_id, max_words=110, overlap_words=25):
            chunk_ids.append(ch.chunk_id)
            doc_ids.append(ch.doc_id)
            texts.append(ch.text)

    queries = [q for q in read_queries(ROOT / "data" / "processed" / "queries.jsonl") if q.split == "test"]

    t0 = time.perf_counter()
    dense_index = DenseIndex.build(chunk_ids, doc_ids, texts)
    build_s = time.perf_counter() - t0
    dense_index.save(ROOT / "index" / "dense")
    print(f"encoded {len(texts):,} chunks in {dense_index.encode_seconds:.0f}s "
          f"({len(texts)/max(dense_index.encode_seconds,1e-9):.0f}/s), dim {dense_index.embeddings.shape[1]}")

    dense_retriever = DenseRetriever(dense_index, titles)
    dense_metrics = evaluate(dense_retriever, queries).as_dict()
    dense_metrics.update({
        "model": dense_index.model_name,
        "dimensions": int(dense_index.embeddings.shape[1]),
        "encode_seconds": round(dense_index.encode_seconds, 1),
        "index_build_seconds": round(build_s, 1),
    })
    payload["runs"]["dense-static"] = dense_metrics
    print(f"dense-static    recall@1 {dense_metrics['recall_at']['1']:.4f} "
          f"recall@10 {dense_metrics['recall_at']['10']:.4f} mrr {dense_metrics['mrr_at_10']:.4f}")

    lexical = LexicalRetriever(LexicalIndex.load(ROOT / "index" / "bm25"), titles)
    hybrid = HybridRetriever(lexical, dense_retriever)
    hybrid_metrics = evaluate(hybrid, queries).as_dict()
    hybrid_metrics.update({"fusion": "reciprocal rank fusion, k=60"})
    payload["runs"]["hybrid-bm25-dense"] = hybrid_metrics
    print(f"hybrid          recall@1 {hybrid_metrics['recall_at']['1']:.4f} "
          f"recall@10 {hybrid_metrics['recall_at']['10']:.4f} mrr {hybrid_metrics['mrr_at_10']:.4f}")

    # Examples for the README, retrieved with the best configuration overall.
    examples = []
    step = max(1, len(queries) // 6)
    for q in queries[::step][:6]:
        hits = hybrid.search(q.question, 3)
        ranked = hybrid.rank_docs(q.question, 10)
        examples.append({
            "question": q.question,
            "gold_answer": q.answer,
            "gold_rank": (ranked.index(q.gold_doc_id) + 1) if q.gold_doc_id in ranked else None,
            "sources": q.source,
            "hits": [
                {"rank": i, "title": h.title, "score": round(h.score, 4), "text": h.text[:400]}
                for i, h in enumerate(hits, start=1)
            ],
        })
    payload["examples"] = {"retriever": "hybrid-bm25-dense", "items": examples}

    payload["dense_available"] = True
    payload["dense_model"] = dense_index.model_name
    best = max(payload["runs"].items(), key=lambda kv: kv[1]["recall_at"]["10"])
    payload["best_config"] = best[0]
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("best:", best[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
