from ragqa.index import LexicalIndex
from ragqa.retrieve import Hit, HybridRetriever, LexicalRetriever

DOCS = [
    ("c1", "d1", "القلب عضو عضلي يضخ الدم."),
    ("c2", "d2", "الاقتصاد المصري ينمو."),
    ("c3", "d3", "مقدمة ابن خلدون كتاب في التاريخ."),
    ("c4", "d3", "ابن خلدون مؤرخ وعالم اجتماع."),
]


def make_retriever():
    index = LexicalIndex.build(
        [d[0] for d in DOCS], [d[1] for d in DOCS], [d[2] for d in DOCS]
    )
    return LexicalRetriever(index)


def test_search_returns_one_chunk_per_passage():
    r = make_retriever()
    hits = r.search("ابن خلدون", k=5)
    doc_ids = [h.doc_id for h in hits]
    assert len(doc_ids) == len(set(doc_ids))


def test_rank_docs_puts_the_right_passage_first():
    r = make_retriever()
    assert r.rank_docs("ابن خلدون", k=3)[0] == "d3"


class FakeDense:
    def __init__(self, order):
        self.order = order

    def rank_docs(self, query, k=10):
        return self.order[:k]

    def search(self, query, k=5):
        return [Hit(d, f"{d}#0", "text", 1.0) for d in self.order[:k]]


def test_rrf_fusion_combines_both_rankings():
    lexical = make_retriever()
    dense = FakeDense(["d2", "d1", "d3"])
    hybrid = HybridRetriever(lexical, dense)
    fused = hybrid.rank_docs("ابن خلدون", k=3)
    # d3 is first for the lexical side and third for the dense side, so it must appear
    assert "d3" in fused


def test_hybrid_search_deduplicates_passages():
    hybrid = HybridRetriever(make_retriever(), FakeDense(["d2", "d1"]))
    hits = hybrid.search("القلب", k=4)
    assert len({h.doc_id for h in hits}) == len(hits)
