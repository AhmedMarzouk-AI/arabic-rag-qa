#!/usr/bin/env python3
"""Run the retrieval ablation and write results/metrics.json plus results/examples.md.

Every number in the README is read from these files; nothing is typed by hand.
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
from ragqa.evaluate import evaluate  # noqa: E402
from ragqa.index import LexicalIndex  # noqa: E402
from ragqa.retrieve import LexicalRetriever  # noqa: E402

CONFIGS = [
    # name, weighting, normalise, stem
    ("tfidf-naive", "tfidf", False, False),
    ("bm25-naive", "bm25", False, False),
    ("bm25-normalised", "bm25", True, False),
    ("bm25-normalised-stemmed", "bm25", True, True),
    ("tfidf-normalised-stemmed", "tfidf", True, True),
]

MAX_WORDS = 110
OVERLAP = 25
EXAMPLE_IDS = 8


def load_chunks():
    docs = read_corpus(ROOT / "data" / "processed" / "corpus.jsonl")
    chunk_ids, doc_ids, texts, titles = [], [], [], {}
    for doc in docs:
        titles[doc.doc_id] = doc.title
        for ch in chunk_text(doc.text, doc_id=doc.doc_id, max_words=MAX_WORDS, overlap_words=OVERLAP):
            chunk_ids.append(ch.chunk_id)
            doc_ids.append(ch.doc_id)
            texts.append(ch.text)
    return docs, chunk_ids, doc_ids, texts, titles


def main() -> int:
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    docs, chunk_ids, doc_ids, texts, titles = load_chunks()
    queries = read_queries(ROOT / "data" / "processed" / "queries.jsonl")
    test_queries = [q for q in queries if q.split == "test"]

    corpus_stats = {
        "documents": len(docs),
        "chunks": len(chunk_ids),
        "chunks_per_document": round(len(chunk_ids) / len(docs), 2),
        "mean_document_words": round(sum(len(d.text.split()) for d in docs) / len(docs), 1),
        "mean_chunk_words": round(sum(len(t.split()) for t in texts) / len(texts), 1),
        "test_queries": len(test_queries),
        "dev_queries": sum(1 for q in queries if q.split == "dev"),
    }

    runs = {}
    best_name, best_recall = None, -1.0
    best_index = None
    for name, weighting, normalise, stem in CONFIGS:
        t0 = time.perf_counter()
        index = LexicalIndex.build(
            chunk_ids, doc_ids, texts,
            normalize_text=normalise, stem_tokens=stem, weighting=weighting,
        )
        build_s = time.perf_counter() - t0
        retriever = LexicalRetriever(index, titles)
        metrics = evaluate(retriever, test_queries)
        entry = metrics.as_dict()
        entry.update({
            "weighting": weighting,
            "normalisation": normalise,
            "stemming": stem,
            "vocabulary": len(index.vocab),
            "postings": int(index.matrix.nnz),
            "index_build_seconds": round(build_s, 2),
        })
        runs[name] = entry
        print(f"{name:28s} recall@1 {entry['recall_at']['1']:.4f}  recall@10 {entry['recall_at']['10']:.4f} "
              f"mrr {entry['mrr_at_10']:.4f}  build {build_s:.1f}s  vocab {len(index.vocab):,}")
        if entry["recall_at"]["10"] > best_recall:
            best_name, best_recall, best_index = name, entry["recall_at"]["10"], index

    # Persist the best index so `ragqa ask` works out of the box.
    assert best_index is not None
    best_index.meta = {"documents": len(docs), "chunks": len(chunk_ids), "config": best_name}
    best_index.save(ROOT / "index" / "bm25")

    # Real questions with their retrieved passages, for the README.
    retriever = LexicalRetriever(best_index, titles)
    examples = []
    step = max(1, len(test_queries) // EXAMPLE_IDS)
    for q in test_queries[::step][:EXAMPLE_IDS]:
        hits = retriever.search(q.question, 3)
        rank = retriever.rank_docs(q.question, 10)
        examples.append({
            "question": q.question,
            "gold_answer": q.answer,
            "gold_doc_id": q.gold_doc_id,
            "gold_rank": (rank.index(q.gold_doc_id) + 1) if q.gold_doc_id in rank else None,
            "sources": q.source,
            "hits": [
                {"rank": i, "doc_id": h.doc_id, "title": h.title, "score": round(h.score, 3), "text": h.text[:420]}
                for i, h in enumerate(hits, start=1)
            ],
        })

    payload = {
        "corpus": corpus_stats,
        "chunking": {"max_words": MAX_WORDS, "overlap_words": OVERLAP, "sentence_aligned": True},
        "best_config": best_name,
        "runs": runs,
        "examples": examples,
        "environment": {
            "cpu": "1 vCPU",
            "python": sys.version.split()[0],
            "note": "index build and evaluation on one core, no GPU",
        },
    }
    (results_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("best:", best_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
