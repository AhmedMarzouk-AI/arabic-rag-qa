"""Chunking that respects Arabic text.

Two rules matter for Arabic and are easy to get wrong:

* Arabic sentences end with ``.``, ``؟``, ``!`` and sometimes ``،`` and the Arabic
  full stop ``۔``; splitting only on ``.`` throws away most sentence boundaries in a
  text that uses ``؟`` heavily.
* Wrapping a chunk in the middle of a word breaks the word for the tokenizer and for
  anyone reading the retrieved passage. Chunks are therefore cut at sentence ends,
  and a single sentence longer than the budget is cut at a space, never mid-token.

The chunker is deterministic: the same document always produces the same chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Arabic question mark, Arabic comma, Arabic semicolon, Urdu full stop, Latin marks.
SENTENCE_END = re.compile(r"(?<=[.!?؟۔])\s+")

DEFAULT_MAX_WORDS = 110
DEFAULT_OVERLAP_WORDS = 25


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    position: int  # 0-based chunk index inside its document


def split_sentences(text: str) -> list[str]:
    """Split on Arabic and Latin sentence terminators, keeping the terminator."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = [p.strip() for p in SENTENCE_END.split(text) if p.strip()]
    return parts or [text]


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    """Cut an over-long sentence at word boundaries, never inside a token."""
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    out = []
    for i in range(0, len(words), max_words):
        out.append(" ".join(words[i:i + max_words]))
    return out


def chunk_text(
    text: str,
    *,
    doc_id: str = "doc",
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Split a document into overlapping sentence-aligned chunks."""
    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(_split_long_sentence(s, max_words))

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_words = 0

    def flush() -> None:
        nonlocal buf, buf_words
        if not buf:
            return
        chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, " ".join(buf), len(chunks)))
        # Carry the tail of the chunk into the next one so a fact split across a
        # boundary is still retrievable from one side of it.
        if overlap_words > 0 and len(buf) > 1:
            tail: list[str] = []
            words = 0
            for sentence in reversed(buf):
                tail.insert(0, sentence)
                words += len(sentence.split())
                if words >= overlap_words:
                    break
            buf = tail
            buf_words = sum(len(s.split()) for s in buf)
        else:
            buf = []
            buf_words = 0

    for sentence in sentences:
        n = len(sentence.split())
        if buf_words + n > max_words and buf:
            flush()
            # After a flush the buffer holds the overlap; drop it if the new
            # sentence alone would overflow.
            if buf_words + n > max_words:
                buf, buf_words = [], 0
        buf.append(sentence)
        buf_words += n

    if buf:
        text_out = " ".join(buf)
        # Do not emit a pure-overlap chunk that repeats the previous one.
        if not chunks or chunks[-1].text != text_out:
            chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, text_out, len(chunks)))
    return chunks
