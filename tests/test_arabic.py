from ragqa.arabic import content_overlap, normalize, stem, tokenize


def test_normalize_unifies_alef_forms():
    assert normalize("أحمد إبراهيم آمن") == "احمد ابراهيم امن"


def test_normalize_removes_diacritics_and_tatweel():
    assert normalize("مُحَمَّدٌ") == "محمد"
    assert normalize("محـــمد") == "محمد"


def test_normalize_maps_ta_marbuta_and_alef_maqsura():
    assert normalize("مدرسة") == "مدرسه"
    assert normalize("مصطفى") == "مصطفي"


def test_normalize_folds_arabic_indic_digits():
    assert normalize("عام ١٩٥٢") == "عام 1952"


def test_normalize_strips_punctuation():
    assert normalize("ما هو؟") == "ما هو"


def test_stem_strips_article_and_plural_suffix():
    assert stem("الكتاب") == "كتاب"
    assert stem("المعلمين") == "معلم"
    assert stem("والطلاب") == "طلاب"


def test_stem_leaves_short_words_alone():
    assert stem("من") == "من"
    assert stem("بيت") == "بيت"


def test_tokenize_naive_keeps_diacritics():
    raw = tokenize("مُحَمَّدٌ", normalize_text=False)
    assert raw == ["مُحَمَّدٌ"]
    assert tokenize("مُحَمَّدٌ") == ["محمد"]


def test_content_overlap_counts_query_terms():
    q = tokenize("عاصمة الأردن", stem_tokens=True)
    assert content_overlap(q, "عمان هي عاصمة الأردن") == 1.0
    assert content_overlap(q, "القلب عضو عضلي") == 0.0
