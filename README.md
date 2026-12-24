# arabic-rag-qa

Arabic retrieval-augmented question answering over 5,545 Arabic Wikipedia passages,
evaluated on 6,037 held-out questions. The retrieval side is measured properly: recall@k,
MRR, and the share of questions whose gold answer actually reaches the generator.

**Best configuration: Hybrid: BM25 + dense, reciprocal rank fusion.**
recall@1 43.5%, recall@5 66.3%,
recall@10 72.8%, MRR@10 0.532,
answer-in-context@5 65.1%.

## What it does

You give it a question in Arabic. It retrieves passages from an indexed Arabic document
collection, and answers from those passages only. Generation is pluggable: any
OpenAI-compatible endpoint configured through environment variables, or a deterministic
extractive answerer that runs with no key and no network.

```bash
python -m ragqa ask "من هو مؤلف كتاب مقدمة ابن خلدون؟"
```

```
Q: من هو مؤلف كتاب مقدمة ابن خلدون؟

A (extractive): ابن خلدون هو عبد الرحمن بن محمد، ابن خلدون أبو زيد، ولي الدين الحضرمي الإشبيلي (1332 - 1406م)، ولد في تونس وشب فيها وتخرّج من جامعة الزيتونة، وليَ الكتابة والوساطة بين الملوك في بلاد المغرب والأندلس ثم انتقل إلى مصر حيث قلده السلطان برقوق قضاء المالكية. ثم استقال من منصبه وانقطع إلى التدريس ...
   extracted from passage [1]
```

## Results

6,037 held-out questions, 5,545 passages, 10,156 chunks.
All runs on one vCPU, no GPU. `seconds` is the full evaluation pass, not the index build.

| Configuration | recall@1 | recall@5 | recall@10 | MRR@10 | answer@5 | eval time |
|---|---|---|---|---|---|---|
| TF-IDF cosine, raw tokens | 29.4% | 50.6% | 58.0% | 0.384 | 50.2% | 4s |
| BM25, raw tokens | 36.5% | 53.1% | 59.3% | 0.436 | 52.9% | 4s |
| BM25, Arabic normalisation | 38.5% | 55.8% | 62.1% | 0.460 | 55.5% | 4s |
| BM25, normalisation + light stemming | 44.4% | 63.2% | 68.9% | 0.524 | 63.1% | 4s |
| TF-IDF cosine, normalisation + stemming | 33.4% | 57.3% | 64.8% | 0.434 | 56.8% | 5s |
| Dense, static multilingual embeddings | 32.9% | 54.4% | 62.0% | 0.420 | 54.4% | 13s |
| Hybrid: BM25 + dense, reciprocal rank fusion | 43.5% | 66.3% | 72.8% | 0.532 | 65.1% | 11s |

![Recall at 1, 5 and 10 by configuration](results/figures/recall_by_config.png)

What the numbers say:

- **Arabic normalisation is worth 2.1 points of recall@1.** BM25 on raw tokens scores 36.5%; unifying alef forms, ta marbuta, ya, diacritics and Arabic-Indic digits takes it to 38.5% with nothing else changed.
- **Light stemming is worth another 5.9 points of recall@1**, and takes recall@10 from 62.1% to 68.9%. This is the single largest gain in the table and it comes from eight lines of affix stripping.
- **BM25 beats TF-IDF cosine by 7.0 points of recall@1** on identical tokens. The length normalisation matters more than the weighting curve at these passage lengths.
- **The dense retriever alone is worse than the tuned lexical one** (32.9% against 44.4% at rank 1, -11.5 points behind). It is a static embedder, not a transformer, and it shows.
- **Fusion is where the dense arm pays off.** Reciprocal rank fusion of BM25 and the static dense retriever reaches 72.8% recall@10, 3.9 points above the best lexical run, while losing 0.9 points at rank 1. If the reader is given the top ten passages, fusion wins. If the reader is given one, the lexical retriever still wins.

## How retrieval works

**Chunking.** Documents are split at Arabic sentence boundaries, using `.` `؟` `!` and the Arabic
full stop, never mid-word. Chunks are 110 words with a 25-word overlap,
so a fact that straddles a boundary is still whole on one side of it. 5,545 passages become
10,156 chunks, 1.83 per passage on average, mean chunk length 79.0 words.

**Normalisation.** Diacritics, Quranic marks and tatweel are removed; alef, ya, ta marbuta,
waw and ya-hamza forms are unified; Arabic-Indic digits become ASCII; punctuation is stripped.
This is measured above, not asserted.

**Stemming.** A conservative affix stripper: definite article, conjunction and preposition
prefixes, possessive and plural suffixes, never shortening a word below three letters. No
morphological analyser, no dictionary.

**Ranking.** Okapi BM25 over a sparse term-chunk matrix, aggregated to passages by taking the
best-scoring chunk per passage. The index persists to disk, so it is built once.

**Dense arm.** `minishlab/blink-multilingual-64M-int8`, a static multilingual embedding model
(256 dimensions, 4s to encode all
10,156 chunks on one core). Static embeddings are a lookup and a pooling step, not a
transformer forward pass, which is why they fit in 1 GB of RAM and run without torch.

**Fusion.** Reciprocal rank fusion, k=60. BM25 scores and cosine similarities are not on the
same scale and do not need to be.

## How generation works

Two paths, and the answer object always says which one produced it.

1. **OpenAI-compatible endpoint.** Set `RAGQA_BASE_URL`, `RAGQA_API_KEY` and `RAGQA_MODEL`.
   The client is standard-library `urllib`, posts to `{base_url}/chat/completions`, and surfaces
   HTTP errors instead of inventing a response. The prompt instructs the model to answer only
   from the retrieved passages, to say so when the answer is not there, and to cite the passage
   number.
2. **Extractive fallback.** No key, no network. It scores the sentences of the retrieved
   passages against the question and returns the best-covering sentence with its citation.

Nothing is hardcoded: no endpoint, no model name, no key. Without configuration the system
answers extractively and says so.

## Examples

Real questions from the held-out set, with what the hybrid retriever returned and where the
gold passage actually ranked.

One of these 4 is a miss, kept in on purpose: the gold passage did not reach the top ten. Scores are reciprocal-rank-fusion values, small by design and
comparable only within a question.

**أي نوع من الطرق يؤدي إلى مزارع المواشي؟**

Gold answer: الطرق الترابية (gold passage ranked 1)

1. **المنطقة 51** (score 0.0328)
   في السابق كان يؤدي إلى المناجم في حوض جروم، ولكنه تحسن منذ إغلاقها. الطريق المتعرج يمر عبر نقاط التفتيش الأمنية، ولكن المنطقة المحظورة حول قاعدة تمتد أكثر إلى الشرق. بعد خروجه من المنطقة المحظورة، طريق بحيرة جرووم ينحدر شرقا إلى سهل وادي Tikaboo، ويمر على مداخ...

**ماذا حدث للصناعات النسيجية وبناء السفن وصناعة الورق في أبردين؟**

Gold answer: تم استبدال هذه الصناعات (gold passage ranked 1)

1. **أبردين (اسكتلندا)** (score 0.0328)
   تقليديا، كانت ابردين موطنا لصيد الأسماك، ومصانع النسيج، وبناء السفن وصنع الورق. تم استبدال هذه الصناعات إلى حد كبير. التقدم التكنولوجي العالي والتصميمات الإلكترونية والتقدم الصناعي، والبحوث في مجال الزراعة والصيد صناعة البترول والتي كانت المسئولة بشكل كبير عن ...

**ما الذي قام كلاً من الأمم المتحدة و الاتحاد الأوروبي و منظمة حلف شمال الأطلسي بشجبه؟**

Gold answer: الاستفتاء (gold passage ranked 2)

1. **بلجيكا** (score 0.0325)
   بلجيكا أو مملكة بلجيكا هي دولة ذات نظام "ملكي اتحادي" في أوروبا الغربية. وهي عضو مؤسس في الاتحاد الأوروبي، وتستضيف مقر الاتحاد الأوروبي، فضلا عن ذلك العديد من المنظمات الدولية الرئيسية الأخرى مثل منظمة حلف شمال الأطلسي....

**ما هي سلسلة سوزان كولنز الأكثر شهرة؟**

Gold answer: مباريات الجوع (gold passage not in the top 10)

1. **مباريات الجوع: ألسنة اللهب** (score 0.0164)
   مباريات الجوع: ألسنة اللهب (بالإنجليزية: The Hunger Games: Catching Fire) هو فيلم خيال علمي ومغامرة مقتبس عن رواية ألسنة اللهب وهي الرواية الثانية ضمن ثلاثية مباريات الجوع للكاتبة سوزان كولنز. الفيلم هو متمم ل مباريات الجوع وهو أيضاً الأصدار الثاني ضمن سلسلة أ...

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

- **Passages are short.** Mean passage length is 115.2 words, because MLQA and ARCD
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
of their gold passages so that a question has to find its own passage among 5,545 others.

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

Everything above was measured on one vCPU with 1 GB of RAM and no GPU, Python 3.10.12,
numpy and scipy only for the lexical path.
