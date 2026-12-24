import numpy as np

from ragqa.index import LexicalIndex

DOCS = [
    ("c1", "d1", "القلب عضو عضلي يضخ الدم في الجسم."),
    ("c2", "d2", "الاقتصاد المصري ينمو مع زيادة الصادرات والسياحة."),
    ("c3", "d3", "مقدمة ابن خلدون كتاب في التاريخ والاجتماع."),
]


def build(**kwargs):
    ids = [d[0] for d in DOCS]
    docs = [d[1] for d in DOCS]
    texts = [d[2] for d in DOCS]
    return LexicalIndex.build(ids, docs, texts, **kwargs)


def test_bm25_ranks_the_matching_chunk_first():
    index = build()
    scores = index.scores("ابن خلدون")
    assert int(np.argmax(scores)) == 2


def test_tfidf_ranks_the_matching_chunk_first():
    index = build(weighting="tfidf")
    scores = index.scores("ابن خلدون")
    assert int(np.argmax(scores)) == 2


def test_empty_query_scores_zero():
    index = build()
    assert index.scores("").sum() == 0.0


def test_unknown_terms_do_not_crash():
    index = build()
    assert index.scores("ززززززز").sum() == 0.0


def test_save_and_load_round_trip(tmp_path):
    index = build()
    index.save(tmp_path)
    loaded = LexicalIndex.load(tmp_path)
    assert loaded.vocab == index.vocab
    assert loaded.texts == index.texts
    a = index.scores("القلب")
    b = loaded.scores("القلب")
    assert np.allclose(a, b)


def test_normalisation_collapses_surface_variants():
    plain = LexicalIndex.build(
        ["c1", "c2"], ["d1", "d2"], ["مدرسة"], normalize_text=False, stem_tokens=False
    )
    tuned = LexicalIndex.build(
        ["c1", "c2"], ["d1", "d2"], ["مدرسه"], normalize_text=True, stem_tokens=False
    )
    assert plain.vocab == {"مدرسة": 0}
    assert tuned.vocab == {"مدرسه": 0}
    combined = LexicalIndex.build(
        ["c1", "c2"], ["d1", "d2"], ["مدرسة", "مدرسه"], normalize_text=True, stem_tokens=False
    )
    assert len(combined.vocab) == 1
