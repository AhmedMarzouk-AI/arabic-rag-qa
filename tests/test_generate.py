import pytest

from ragqa.generate import OpenAICompatClient, answer_question, build_prompt, extractive_answer
from ragqa.retrieve import Hit

HITS = [
    Hit("d1", "c1", "مقدمة ابن خلدون كتاب في التاريخ والاجتماع.", 9.0),
    Hit("d2", "c2", "القلب عضو عضلي يضخ الدم.", 1.0),
]


def test_prompt_includes_every_passage():
    prompt = build_prompt("من كتب المقدمة؟", HITS)
    assert "[1]" in prompt and "[2]" in prompt
    assert "من كتب المقدمة؟" in prompt


def test_extractive_answer_picks_the_matching_sentence():
    ans = extractive_answer("من كتب مقدمة ابن خلدون؟", HITS)
    assert ans.method == "extractive"
    assert "ابن خلدون" in ans.text


def test_extractive_answer_says_so_when_nothing_matches():
    ans = extractive_answer("كم عدد سكان طوكيو؟", HITS)
    assert ans.text == ""
    assert "no sentence" in ans.note


def test_client_without_environment_is_not_configured(monkeypatch):
    for var in ("RAGQA_BASE_URL", "RAGQA_API_KEY", "RAGQA_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    client = OpenAICompatClient()
    assert not client.configured
    with pytest.raises(RuntimeError):
        client.chat("مرحبا")


def test_unconfigured_client_falls_back_to_extractive(monkeypatch):
    for var in ("RAGQA_BASE_URL", "RAGQA_API_KEY", "RAGQA_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    ans = answer_question("من كتب المقدمة؟", HITS)
    assert ans.method == "extractive"


def test_configured_client_is_detected(monkeypatch):
    monkeypatch.setenv("RAGQA_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("RAGQA_MODEL", "some-model")
    assert OpenAICompatClient().configured
