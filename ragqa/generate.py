"""Answer generation: a pluggable OpenAI-compatible client plus an extractive fallback.

Two rules govern this module.

1. Nothing is hardcoded. The endpoint, key and model come from the environment
   (``RAGQA_BASE_URL``, ``RAGQA_API_KEY``, ``RAGQA_MODEL``) and are read at call time.
2. No key means no pretending. Without a configured endpoint the system answers
   extractively, by picking the best-scoring sentence out of the retrieved passages
   and citing it. That is a real answer to the question, produced by code that is in
   this repository, and the answer object says which path produced it.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .arabic import content_overlap, tokenize
from .retrieve import Hit

DEFAULT_SYSTEM_PROMPT = (
    "أنت مساعد يجيب على الأسئلة بالاعتماد فقط على المقاطع المسترجعة أدناه. "
    "إذا لم يكن الجواب موجودا في المقاطع، قل إن المعلومات غير متوفرة في المصادر ولا تخمّن. "
    "اذكر رقم المقطع الذي أخذت منه الجواب، واجعل الجواب قصيرا."
)


@dataclass
class Answer:
    question: str
    text: str
    method: str  # "extractive" or "llm"
    sources: list[Hit] = field(default_factory=list)
    model: str | None = None
    note: str = ""


def build_prompt(question: str, hits: list[Hit], max_chars_per_passage: int = 900) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        text = hit.text[:max_chars_per_passage].strip()
        blocks.append(f"[{i}] {text}")
    context = "\n\n".join(blocks)
    return (
        "المقاطع المسترجعة:\n\n"
        f"{context}\n\n"
        f"السؤال: {question}\n"
        "الجواب:"
    )


def extractive_answer(question: str, hits: list[Hit], max_sentences: int = 2) -> Answer:
    """Pick the sentences in the retrieved passages that best cover the question."""
    q_tokens = tokenize(question, stem_tokens=True)
    scored: list[tuple[float, int, str]] = []
    for idx, hit in enumerate(hits):
        # Arabic sentence boundaries: full stop, question mark, Arabic question mark.
        for sentence in re.split(r"(?<=[.!?؟۔])\s+", hit.text):
            sentence = sentence.strip()
            if len(sentence.split()) < 3:
                continue
            overlap = content_overlap(q_tokens, sentence)
            if overlap == 0:
                continue
            # Prefer earlier passages slightly, so the top hit wins ties.
            scored.append((overlap - 0.02 * idx, idx, sentence))
    scored.sort(key=lambda t: -t[0])
    chosen = scored[:max_sentences]
    if not chosen:
        return Answer(question, "", "extractive", hits, note="no sentence in the retrieved passages covers the question")
    text = " ".join(s for _, _, s in chosen)
    citation = chosen[0][1] + 1
    return Answer(question, text, "extractive", hits, note=f"extracted from passage [{citation}]")


class OpenAICompatClient:
    """Minimal chat-completions client for any OpenAI-compatible endpoint."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
                 timeout: float = 60.0):
        self.base_url = (base_url or os.environ.get("RAGQA_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("RAGQA_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.model = model or os.environ.get("RAGQA_MODEL") or ""
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.model)

    def chat(self, prompt: str, system: str = DEFAULT_SYSTEM_PROMPT) -> str:
        if not self.configured:
            raise RuntimeError("no OpenAI-compatible endpoint configured")
        url = self.base_url
        if not url.endswith("/chat/completions"):
            url = url + "/chat/completions"
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # surfaced, never faked
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"endpoint returned HTTP {exc.code}: {detail}") from exc
        try:
            return payload["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as exc:
            raise RuntimeError(f"unexpected response shape: {json.dumps(payload)[:300]}") from exc


def answer_question(
    question: str,
    hits: list[Hit],
    *,
    client: OpenAICompatClient | None = None,
    use_llm: bool = True,
) -> Answer:
    """Answer from the retrieved passages, with the LLM when one is configured."""
    client = client or OpenAICompatClient()
    if use_llm and client.configured:
        text = client.chat(build_prompt(question, hits))
        return Answer(question, text, "llm", hits, model=client.model)
    return extractive_answer(question, hits)
