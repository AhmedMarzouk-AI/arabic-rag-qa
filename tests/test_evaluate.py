from ragqa.data import Query
from ragqa.evaluate import evaluate

QUERIES = [
    Query("q1", "سؤال أول", "d1", "جواب", "mlqa", "test"),
    Query("q2", "سؤال ثاني", "d2", "جواب", "mlqa", "test"),
]


class PerfectRetriever:
    def rank_docs(self, query, k=10):
        return ["d1", "d2"] if "أول" in query else ["d2", "d1"]

    def search(self, query, k=5):
        from ragqa.retrieve import Hit

        return [Hit("d1", "c1", "جواب", 1.0)]


class WrongRetriever:
    def rank_docs(self, query, k=10):
        return ["zzz", "yyy"]

    def search(self, query, k=5):
        return []


def test_perfect_retriever_scores_one():
    m = evaluate(PerfectRetriever(), QUERIES)
    assert m.recall_at[1] == 1.0
    assert m.mrr_at_10 == 1.0
    assert m.answer_in_context == 1.0


def test_wrong_retriever_scores_zero():
    m = evaluate(WrongRetriever(), QUERIES)
    assert m.recall_at[10] == 0.0
    assert m.mrr_at_10 == 0.0
