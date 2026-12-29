"""Dataset loading and corpus construction.

Two Arabic reading-comprehension datasets are used, both with a gold passage per
question, which is what makes retrieval measurable:

* MLQA (Lewis et al., 2019), the Arabic half: 5,335 test and 517 dev questions over
  Arabic Wikipedia paragraphs.
* ARCD (Hugging Face ``arcd``, MIT): 1,395 questions over Arabic Wikipedia articles.

The corpus is the union of every unique gold passage, so a question has to find its
own passage among thousands of others. Nothing is trained on either dataset; both
are only ever used for evaluation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .arabic import normalize


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    source: str


@dataclass
class Query:
    qid: str
    question: str
    gold_doc_id: str
    answer: str
    source: str
    split: str


def _doc_id(source: str, text: str) -> str:
    """Stable id from the passage text, so re-runs produce the same ids."""
    return f"{source}-{hashlib.sha1(normalize(text).encode('utf-8')).hexdigest()[:12]}"


def load_mlqa(path: str | Path, split: str) -> tuple[list[Document], list[Query]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    docs: dict[str, Document] = {}
    queries: list[Query] = []
    for article in data["data"]:
        title = article.get("title", "")
        for para in article["paragraphs"]:
            text = para["context"].strip()
            if not text:
                continue
            doc_id = _doc_id("mlqa", text)
            docs.setdefault(doc_id, Document(doc_id, title, text, "mlqa"))
            for qa in para["qas"]:
                answers = qa.get("answers") or []
                queries.append(
                    Query(
                        qid=f"mlqa-{qa['id']}",
                        question=qa["question"].strip(),
                        gold_doc_id=doc_id,
                        answer=answers[0]["text"].strip() if answers else "",
                        source="mlqa",
                        split=split,
                    )
                )
    return list(docs.values()), queries


def load_arcd(path: str | Path, split: str) -> tuple[list[Document], list[Query]]:
    import pyarrow.parquet as pq  # imported here so the rest of the package has no pyarrow dependency

    table = pq.read_table(path)
    docs: dict[str, Document] = {}
    queries: list[Query] = []
    for row in table.to_pylist():
        text = (row.get("context") or "").strip()
        if not text:
            continue
        doc_id = _doc_id("arcd", text)
        docs.setdefault(doc_id, Document(doc_id, row.get("title", ""), text, "arcd"))
        answers = row.get("answers") or {}
        texts = answers.get("text") or []
        queries.append(
            Query(
                qid=f"arcd-{row['id']}",
                question=(row.get("question") or "").strip(),
                gold_doc_id=doc_id,
                answer=texts[0].strip() if texts else "",
                source="arcd",
                split=split,
            )
        )
    return list(docs.values()), queries


def build_corpus(raw_dir: str | Path, out_dir: str | Path) -> dict:
    """Read the raw files, write corpus.jsonl and queries.jsonl, return counts."""
    raw, out = Path(raw_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    docs: dict[str, Document] = {}
    queries: list[Query] = []

    for path, split in (
        (raw / "mlqa_test_ar.json", "test"),
        (raw / "mlqa_dev_ar.json", "dev"),
    ):
        d, q = load_mlqa(path, split)
        for doc in d:
            docs.setdefault(doc.doc_id, doc)
        queries.extend(q)

    for path, split in (
        (raw / "arcd_validation.parquet", "test"),
        (raw / "arcd_train.parquet", "dev"),
    ):
        d, q = load_arcd(path, split)
        for doc in d:
            docs.setdefault(doc.doc_id, doc)
        queries.extend(q)

    # A question whose gold passage somehow did not make it into the corpus is
    # dropped rather than scored against nothing.
    queries = [q for q in queries if q.gold_doc_id in docs]

    with (out / "corpus.jsonl").open("w", encoding="utf-8") as fh:
        for doc in docs.values():
            fh.write(json.dumps(doc.__dict__, ensure_ascii=False) + "\n")
    with (out / "queries.jsonl").open("w", encoding="utf-8") as fh:
        for q in queries:
            fh.write(json.dumps(q.__dict__, ensure_ascii=False) + "\n")

    counts = {
        "documents": len(docs),
        "queries": len(queries),
        "documents_by_source": {
            s: sum(1 for d in docs.values() if d.source == s) for s in ("mlqa", "arcd")
        },
        "queries_by_split": {
            s: sum(1 for q in queries if q.split == s) for s in ("test", "dev")
        },
        "queries_by_source": {
            s: sum(1 for q in queries if q.source == s) for s in ("mlqa", "arcd")
        },
    }
    (out / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


def read_corpus(path: str | Path) -> list[Document]:
    return [Document(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def read_queries(path: str | Path) -> list[Query]:
    return [Query(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
