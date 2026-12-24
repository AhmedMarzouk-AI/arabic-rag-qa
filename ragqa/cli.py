"""Command line: build an index, ask a question, or run the evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chunking import chunk_text
from .data import read_corpus, read_queries
from .evaluate import evaluate
from .generate import OpenAICompatClient, answer_question
from .index import LexicalIndex
from .retrieve import LexicalRetriever


def _load_chunks(corpus_path: str, *, max_words: int, overlap_words: int):
    docs = read_corpus(corpus_path)
    chunk_ids, doc_ids, texts = [], [], []
    for doc in docs:
        for ch in chunk_text(doc.text, doc_id=doc.doc_id, max_words=max_words, overlap_words=overlap_words):
            chunk_ids.append(ch.chunk_id)
            doc_ids.append(ch.doc_id)
            texts.append(ch.text)
    return docs, chunk_ids, doc_ids, texts


def cmd_build(args: argparse.Namespace) -> int:
    docs, chunk_ids, doc_ids, texts = _load_chunks(
        args.corpus, max_words=args.max_words, overlap_words=args.overlap
    )
    index = LexicalIndex.build(
        chunk_ids,
        doc_ids,
        texts,
        normalize_text=not args.no_normalize,
        stem_tokens=not args.no_stem,
        weighting=args.weighting,
    )
    index.meta = {
        "documents": len(docs),
        "chunks": len(chunk_ids),
        "vocabulary": len(index.vocab),
        "postings": int(index.matrix.nnz),
        "max_words": args.max_words,
        "overlap_words": args.overlap,
    }
    index.save(args.out)
    print(json.dumps(index.meta, indent=2))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    index = LexicalIndex.load(args.index)
    retriever = LexicalRetriever(index)
    hits = retriever.search(args.question, args.k)
    client = OpenAICompatClient()
    result = answer_question(args.question, hits, client=client, use_llm=not args.no_llm)
    payload = {
        "question": result.question,
        "answer": result.text,
        "method": result.method,
        "model": result.model,
        "note": result.note,
        "sources": [
            {"rank": i, "doc_id": h.doc_id, "chunk_id": h.chunk_id, "score": round(h.score, 4), "text": h.text}
            for i, h in enumerate(hits, start=1)
        ],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(f"Q: {result.question}\n")
    print(f"A ({result.method}): {result.text}\n")
    if result.note:
        print(f"   {result.note}\n")
    for i, h in enumerate(hits, start=1):
        print(f"[{i}] score {h.score:.3f}  {h.doc_id}")
        print(f"    {h.text[:300]}{'...' if len(h.text) > 300 else ''}\n")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    index = LexicalIndex.load(args.index)
    retriever = LexicalRetriever(index)
    queries = read_queries(args.queries)
    if args.split:
        queries = [q for q in queries if q.split == args.split]
    if args.limit:
        queries = queries[: args.limit]
    metrics = evaluate(retriever, queries, answer_k=args.answer_k)
    print(json.dumps(metrics.as_dict(), indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(metrics.as_dict(), indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragqa", description="Arabic retrieval-augmented question answering")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="build an index from a corpus.jsonl")
    p.add_argument("--corpus", default="data/processed/corpus.jsonl")
    p.add_argument("--out", default="index/bm25")
    p.add_argument("--weighting", choices=["bm25", "tfidf"], default="bm25")
    p.add_argument("--no-normalize", action="store_true", help="disable Arabic normalisation (baseline)")
    p.add_argument("--no-stem", action="store_true", help="disable light stemming")
    p.add_argument("--max-words", type=int, default=110)
    p.add_argument("--overlap", type=int, default=25)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("ask", help="ask a question against a built index")
    p.add_argument("question")
    p.add_argument("--index", default="index/bm25")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--no-llm", action="store_true", help="use the extractive answerer only")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="evaluate retrieval")
    p.add_argument("--index", default="index/bm25")
    p.add_argument("--queries", default="data/processed/queries.jsonl")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--answer-k", type=int, default=5)
    p.add_argument("--out")
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
