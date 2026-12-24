from ragqa.chunking import chunk_text, split_sentences


def test_split_sentences_handles_arabic_question_mark():
    text = "ما هذا؟ هذا كتاب. هل فهمت! نعم"
    assert split_sentences(text) == ["ما هذا؟", "هذا كتاب.", "هل فهمت!", "نعم"]


def test_chunk_ids_are_deterministic():
    text = " ".join(["جملة رقم واحد."] * 30)
    a = chunk_text(text, doc_id="d1", max_words=20, overlap_words=5)
    b = chunk_text(text, doc_id="d1", max_words=20, overlap_words=5)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert [c.text for c in a] == [c.text for c in b]


def test_chunks_respect_word_budget():
    text = " ".join(["هذه جملة قصيرة للاختبار."] * 40)
    chunks = chunk_text(text, doc_id="d", max_words=25, overlap_words=5)
    assert chunks
    assert all(len(c.text.split()) <= 30 for c in chunks)


def test_long_sentence_is_split_at_word_boundary():
    text = " ".join(f"كلمة{i}" for i in range(250))
    chunks = chunk_text(text, doc_id="d", max_words=50, overlap_words=0)
    assert len(chunks) >= 5
    # no chunk may start or end with a partial word
    assert all(w.startswith("كلمة") for c in chunks for w in c.text.split())


def test_empty_text_gives_no_chunks():
    assert chunk_text("", doc_id="d") == []


def test_positions_are_sequential():
    chunks = chunk_text(" ".join(["جملة."] * 60), doc_id="d", max_words=15, overlap_words=3)
    assert [c.position for c in chunks] == list(range(len(chunks)))
