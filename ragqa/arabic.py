"""Arabic text normalisation, tokenisation and light stemming.

Everything here is deterministic and dependency-free, so the retriever behaves the
same on any machine. The point of the module is that Arabic surface forms vary far
more than the words behind them: أ/إ/آ/ا are the same letter to a reader, ة and ه are
used interchangeably at word end, diacritics and tatweel are decoration, and Arabic
-Indic digits are still digits. A lexical retriever that ignores this treats one word
as four and loses recall. Section 4 of the README measures exactly that.
"""
from __future__ import annotations

import re
import unicodedata

# Tashkeel (harakat), Quranic annotation marks and tatweel.
DIACRITICS = "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640"

ARABIC_LETTERS = "\u0621-\u063a\u0641-\u064a\u066e-\u06d3"
LATIN = "a-zA-Z"
DIGITS = "0-9"

# Characters that carry no lexical content in Arabic running text.
PUNCT = (
    "\u060c\u061b\u061f\u066a\u066b\u066c\u066d\u06d4"  # Arabic comma, semicolon, question, marks
    "\u00ab\u00bb\u2018\u2019\u201c\u201d\u2013\u2014\u2026"  # guillemets, quotes, dashes, ellipsis
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)

TOKEN_RE = re.compile(f"[{ARABIC_LETTERS}{LATIN}{DIGITS}]+")
# The naive baseline tokenises the raw text, diacritics and all, which is the point
# of it being a baseline.
RAW_TOKEN_RE = re.compile(f"[{ARABIC_LETTERS}{DIACRITICS}{LATIN}{DIGITS}]+")

# Prefixes that attach to nouns and verbs. Ordered longest first so that
# "والكتاب" loses "وال" rather than "و".
PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك", "ل")

# Suffixes: possessive and plural endings, plus the feminine marker.
SUFFIXES = ("ها", "هم", "هن", "كما", "كم", "كن", "نا", "ات", "ون", "ين", "ان", "ية", "ه", "ة", "ي", "ك", "ت")

MIN_STEM = 3

ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
EXTENDED_ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}

ALEF_FORMS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ٲ": "ا", "ٳ": "ا"})


def strip_diacritics(text: str) -> str:
    """Remove harakat, Quranic marks and tatweel."""
    return re.sub(f"[{DIACRITICS}]", "", text)


def normalize(text: str) -> str:
    """Normalise Arabic surface variation without changing the words.

    Removes diacritics and tatweel, unifies alef and ya forms, maps ta marbuta to
    ha, folds Arabic-Indic digits to ASCII, strips punctuation and collapses
    whitespace. No stemming happens here; that is :func:`stem`.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = strip_diacritics(text)
    text = text.translate(ALEF_FORMS)
    text = text.translate(ARABIC_INDIC).translate(EXTENDED_ARABIC_INDIC)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(f"[{PUNCT}]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def stem(token: str) -> str:
    """Strip one layer of Arabic affixes. Deliberately conservative.

    This is not a morphological analyser and does not try to be: it removes the
    definite article, the conjunction and preposition prefixes, and the common
    possessive and plural suffixes, and refuses to shorten a word below three
    letters. Anything more aggressive starts merging words that mean different
    things, which costs precision.
    """
    if len(token) <= MIN_STEM:
        return token
    for p in PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= MIN_STEM:
            token = token[len(p):]
            break
    for s in SUFFIXES:
        if token.endswith(s) and len(token) - len(s) >= MIN_STEM:
            token = token[: -len(s)]
            break
    return token


def tokenize(text: str, *, normalize_text: bool = True, stem_tokens: bool = False) -> list[str]:
    """Split text into tokens.

    ``normalize_text=False`` gives the naive baseline used in the ablation: raw
    tokens with diacritics, alef variants and punctuation still attached.
    """
    if normalize_text:
        text = normalize(text)
    else:
        text = text.lower()
    tokens = (TOKEN_RE if normalize_text else RAW_TOKEN_RE).findall(text)
    if stem_tokens:
        tokens = [stem(t) for t in tokens]
    return tokens


# Function words that carry no answer information. Kept short on purpose: this is a
# stoplist for the extractive fallback, not a linguistic claim.
STOPWORDS = frozenset(
    """في من على عن إلى الى مع هذا هذه ذلك تلك التي الذي الذين هو هي هم كان كانت يكون
    ما ماذا هل ثم قد لقد أو او و لكن لا لم لن كل بعض بين عند حتى إذا اذا كما أي اي
    the a an of to in on for and or is are was were""".split()
)


def content_overlap(query_tokens: list[str], sentence: str, *, stem_tokens: bool = True) -> float:
    """Fraction of query terms present in a sentence, for the extractive answerer."""
    sent = set(tokenize(sentence, stem_tokens=stem_tokens))
    if not sent:
        return 0.0
    q = [t for t in query_tokens if t and t not in STOPWORDS]
    if not q:
        return 0.0
    hits = sum(1 for t in q if t in sent)
    return hits / len(q)
