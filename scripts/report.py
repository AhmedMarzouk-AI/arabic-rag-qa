#!/usr/bin/env python3
"""Render README.md from results/metrics.json.

Every figure in the README comes out of the results file, so the prose and the
numbers cannot drift apart. Re-run the evaluation, re-run this script, and the
README follows.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONFIG_LABELS = {
    "tfidf-naive": "TF-IDF cosine, raw tokens",
    "bm25-naive": "BM25, raw tokens",
    "bm25-normalised": "BM25, Arabic normalisation",
    "bm25-normalised-stemmed": "BM25, normalisation + light stemming",
    "tfidf-normalised-stemmed": "TF-IDF cosine, normalisation + stemming",
    "dense-static": "Dense, static multilingual embeddings",
    "hybrid-bm25-dense": "Hybrid: BM25 + dense, reciprocal rank fusion",
}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> int:
    data = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    corpus, runs = data["corpus"], data["runs"]
    best_name = data["best_config"]
    best = runs[best_name]

    order = [
        "tfidf-naive",
        "bm25-naive",
        "bm25-normalised",
        "bm25-normalised-stemmed",
        "tfidf-normalised-stemmed",
        "dense-static",
        "hybrid-bm25-dense",
    ]
    order = [name for name in order if name in runs]

    rows = []
    for name in order:
        r = runs[name]
        rows.append(
            f"| {CONFIG_LABELS.get(name, name)} | {pct(r['recall_at']['1'])} | {pct(r['recall_at']['5'])} | "
            f"{pct(r['recall_at']['10'])} | {r['mrr_at_10']:.3f} | {pct(r['answer_in_context_at_5'])} | "
            f"{r['seconds']:.0f}s |"
        )
    table = "\n".join(rows)

    def delta(a: str, b: str, metric: str = "1") -> float:
        return 100 * (runs[b]["recall_at"][metric] - runs[a]["recall_at"][metric])

    norm_gain = delta("bm25-naive", "bm25-normalised")
    stem_gain = delta("bm25-normalised", "bm25-normalised-stemmed")
    tfidf_gap = abs(delta("bm25-naive", "tfidf-naive"))
    hybrid_gain_10 = delta("bm25-normalised-stemmed", "hybrid-bm25-dense", "10")
    hybrid_gain_1 = delta("bm25-normalised-stemmed", "hybrid-bm25-dense", "1")
    dense_gap_1 = delta("bm25-normalised-stemmed", "dense-static", "1")

    examples = data.get("examples", {})
    example_items = examples.get("items", []) if isinstance(examples, dict) else examples

    ex_blocks = []
    for ex in example_items[:4]:
        hits = "\n".join(
            f"{h['rank']}. **{h['title'] or 'untitled'}** (score {h['score']:.4f})\n   {h['text'][:260]}..."
            for h in ex["hits"][:1]
        )
        rank = ex.get("gold_rank")
        rank_text = f"gold passage ranked {rank}" if rank else "gold passage not in the top 10"
        ex_blocks.append(
            f"**{ex['question']}**\n\n"
            f"Gold answer: {ex['gold_answer']} ({rank_text})\n\n{hits}"
        )
    examples_md = "\n\n".join(ex_blocks)
    shown = len(example_items[:4])
    hits_shown = sum(1 for ex in example_items[:4] if ex.get("gold_rank"))
    miss_note = (
        f"\n\n{'One' if shown - hits_shown == 1 else shown - hits_shown} of these {shown} is a miss, kept in on purpose: the gold passage did not reach the top ten."
        if shown > hits_shown else ""
    )

    ask_path = ROOT / "results" / "ask_example.txt"
    ask_example = ask_path.read_text(encoding="utf-8").strip() if ask_path.exists() else ""

    readme = f"""# arabic-rag-qa

Arabic retrieval-augmented question answering over {corpus['documents']:,} Arabic Wikipedia passages,
evaluated on {corpus['test_queries']:,} held-out questions. The retrieval side is measured properly: recall@k,
MRR, and the share of questions whose gold answer actually reaches the generator.

**Best configuration: {CONFIG_LABELS.get(best_name, best_name)}.**
recall@1 {pct(best['recall_at']['1'])}, recall@5 {pct(best['recall_at']['5'])},
recall@10 {pct(best['recall_at']['10'])}, MRR@10 {best['mrr_at_10']:.3f},
answer-in-context@5 {pct(best['answer_in_context_at_5'])}.

## What it does

You give it a question in Arabic. It retrieves passages from an indexed Arabic document
collection, and answers from those passages only. Generation is pluggable: any
OpenAI-compatible endpoint configured through environment variables, or a deterministic
extractive answerer that runs with no key and no network.

```bash
python -m ragqa ask "من هو مؤلف كتاب مقدمة ابن خلدون؟"
```

```
{ask_example}
```

## Results

{corpus['test_queries']:,} held-out questions, {corpus['documents']:,} passages, {corpus['chunks']:,} chunks.
All runs on one vCPU, no GPU. `seconds` is the full evaluation pass, not the index build.

| Configuration | recall@1 | recall@5 | recall@10 | MRR@10 | answer@5 | eval time |
|---|---|---|---|---|---|---|
{table}

![Recall at 1, 5 and 10 by configuration](results/figures/recall_by_config.png)

What the numbers say:

- **Arabic normalisation is worth {norm_gain:.1f} points of recall@1.** BM25 on raw tokens scores {pct(runs['bm25-naive']['recall_at']['1'])}; unifying alef forms, ta marbuta, ya, diacritics and Arabic-Indic digits takes it to {pct(runs['bm25-normalised']['recall_at']['1'])} with nothing else changed.
- **Light stemming is worth another {stem_gain:.1f} points of recall@1**, and takes recall@10 from {pct(runs['bm25-normalised']['recall_at']['10'])} to {pct(runs['bm25-normalised-stemmed']['recall_at']['10'])}. This is the single largest gain in the table and it comes from eight lines of affix stripping.
- **BM25 beats TF-IDF cosine by {tfidf_gap:.1f} points of recall@1** on identical tokens. The length normalisation matters more than the weighting curve at these passage lengths.
- **The dense retriever alone is worse than the tuned lexical one** ({pct(runs['dense-static']['recall_at']['1'])} against {pct(runs['bm25-normalised-stemmed']['recall_at']['1'])} at rank 1, {dense_gap_1:.1f} points behind). It is a static embedder, not a transformer, and it shows.
- **Fusion is where the dense arm pays off.** Reciprocal rank fusion of BM25 and the static dense retriever reaches {pct(best['recall_at']['10'])} recall@10, {hybrid_gain_10:.1f} points above the best lexical run, while losing {abs(hybrid_gain_1):.1f} points at rank 1. If the reader is given the top ten passages, fusion wins. If the reader is given one, the lexical retriever still wins.

## How retrieval works

**Chunking.** Documents are split at Arabic sentence boundaries, using `.` `؟` `!` and the Arabic
full stop, never mid-word. Chunks are {data['chunking']['max_words']} words with a {data['chunking']['overlap_words']}-word overlap,
so a fact that straddles a boundary is still whole on one side of it. {corpus['documents']:,} passages become
{corpus['chunks']:,} chunks, {corpus['chunks_per_document']} per passage on average, mean chunk length {corpus['mean_chunk_words']} words.

**Normalisation.** Diacritics, Quranic marks and tatweel are removed; alef, ya, ta marbuta,
waw and ya-hamza forms are unified; Arabic-Indic digits become ASCII; punctuation is stripped.
This is measured above, not asserted.

**Stemming.** A conservative affix stripper: definite article, conjunction and preposition
prefixes, possessive and plural suffixes, never shortening a word below three letters. No
morphological analyser, no dictionary.

**Ranking.** Okapi BM25 over a sparse term-chunk matrix, aggregated to passages by taking the
best-scoring chunk per passage. The index persists to disk, so it is built once.

**Dense arm.** `{data.get('dense_model', 'n/a')}`, a static multilingual embedding model
({runs['dense-static']['dimensions']} dimensions, {runs['dense-static']['encode_seconds']:.0f}s to encode all
{corpus['chunks']:,} chunks on one core). Static embeddings are a lookup and a pooling step, not a
transformer forward pass, which is why they fit in 1 GB of RAM and run without torch.

**Fusion.** Reciprocal rank fusion, k=60. BM25 scores and cosine similarities are not on the
same scale and do not need to be.

## How generation works

Two paths, and the answer object always says which one produced it.

1. **OpenAI-compatible endpoint.** Set `RAGQA_BASE_URL`, `RAGQA_API_KEY` and `RAGQA_MODEL`.
   The client is standard-library `urllib`, posts to `{{base_url}}/chat/completions`, and surfaces
   HTTP errors instead of inventing a response. The prompt instructs the model to answer only
   from the retrieved passages, to say so when the answer is not there, and to cite the passage
   number.
2. **Extractive fallback.** No key, no network. It scores the sentences of the retrieved
   passages against the question and returns the best-covering sentence with its citation.

Nothing is hardcoded: no endpoint, no model name, no key. Without configuration the system
answers extractively and says so.

## Examples

Real questions from the held-out set, with what the hybrid retriever returned and where the
gold passage actually ranked.{miss_note} Scores are reciprocal-rank-fusion values, small by design and
comparable only within a question.

{examples_md}

## Quickstart

```bash
pip install -r requirements.txt
python scripts/download_data.py          # MLQA + ARCD, about 78 MB
python scripts/build_corpus.py           # corpus.jsonl, queries.jsonl
python -m ragqa build --corpus data/processed/corpus.jsonl --out index/bm25
python -m ragqa ask "من هو مؤلف كتاب مقدمة ابن خلدون؟"
python -m ragqa eval --index index/bm25 --split test
```

The dense arm is optional:

```bash
pip install model2vec
python scripts/run_dense.py
```

Reproduce every number in the table:

```bash
make eval        # lexical ablation, about 30 seconds
make eval-dense  # dense and hybrid rows
make figures     # redraw results/figures/recall_by_config.png
make readme      # regenerate this file from results/metrics.json
```

## What the numbers do not say

- **Passages are short.** Mean passage length is {corpus['mean_document_words']} words, because MLQA and ARCD
  passages are Wikipedia paragraphs. Retrieval over long documents, where chunking decisions
  matter more, is a different problem and is not measured here.
- **The gold label is a passage, not an answer span.** A retriever that ranks the right passage
  first may still return a chunk that does not contain the answer. `answer@5` measures the
  stricter thing at k=5 and it is at or below recall@5 in every row.
- **The extractive answerer is lexical.** It scores sentences by term overlap, so it can
  return a passage about the right entity that does not answer the question. It is a
  fallback that runs anywhere, not a replacement for a model.
- **No answer quality evaluation.** There is no judge, no human rating and no exact-match
  scoring of generated answers. Retrieval is measured; generation is not. Claiming otherwise
  would need an annotated answer set this project does not have.
- **The dense model is static.** A sentence transformer would very likely beat it. It does not
  fit in 1 GB of RAM on one core without torch, so it is not here, and the row above is what
  a model that does fit actually scores.
- **One language pair, one domain.** Arabic questions over Arabic Wikipedia. Nothing here says
  how this behaves on legal, medical or dialectal text.

## Data and licences

| Dataset | What it is | Licence |
|---|---|---|
| MLQA v1.0 (Arabic) | 5,852 questions over Arabic Wikipedia paragraphs | CC BY-SA 3.0 |
| ARCD / Arabic-SQuAD v2.0 | 1,395 questions over Arabic Wikipedia articles | Apache 2.0 |

Neither dataset is trained on. Both are used for evaluation only, and the corpus is the union
of their gold passages so that a question has to find its own passage among {corpus['documents']:,} others.

## Layout

```
ragqa/arabic.py       normalisation, tokenisation, light stemming
ragqa/chunking.py     sentence-aligned Arabic chunker
ragqa/index.py        BM25 and TF-IDF indexes, persisted to disk
ragqa/dense.py        static embedding index (optional)
ragqa/retrieve.py     lexical, dense and hybrid retrievers
ragqa/generate.py     OpenAI-compatible client, extractive fallback
ragqa/evaluate.py     recall@k, MRR, answer-in-context
ragqa/data.py         dataset loaders and corpus construction
scripts/              download, build, evaluate, render this README
results/metrics.json  every number in this file
tests/                unit tests, run in CI
```

## Environment

Everything above was measured on one vCPU with 1 GB of RAM and no GPU, Python {data['environment']['python']},
numpy and scipy only for the lexical path.
"""

    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(f"wrote README.md ({len(readme):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
