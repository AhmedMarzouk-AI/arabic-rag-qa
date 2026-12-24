"""End-to-end check of the OpenAI-compatible client against a local mock endpoint.

No network, no key, no real model: a throwaway HTTP server answers one request so the
URL construction, the request body and the response parsing are all exercised.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ragqa.generate import OpenAICompatClient, answer_question
from ragqa.retrieve import Hit

HITS = [Hit("d1", "c1", "مقدمة ابن خلدون كتاب في التاريخ والاجتماع.", 9.0)]
SEEN = {}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        SEEN["path"] = self.path
        SEEN["model"] = body["model"]
        SEEN["auth"] = self.headers.get("Authorization")
        payload = {"choices": [{"message": {"content": "ابن خلدون، من المقطع [1]."}}]}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # silence the test output
        pass


@pytest.fixture()
def server():
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


def test_client_posts_to_chat_completions_and_parses_the_answer(server, monkeypatch):
    monkeypatch.setenv("RAGQA_BASE_URL", server)
    monkeypatch.setenv("RAGQA_MODEL", "mock-model")
    monkeypatch.setenv("RAGQA_API_KEY", "test-key")
    client = OpenAICompatClient()
    assert client.configured
    answer = answer_question("من كتب المقدمة؟", HITS, client=client)
    assert answer.method == "llm"
    assert "ابن خلدون" in answer.text
    assert SEEN["path"] == "/v1/chat/completions"
    assert SEEN["model"] == "mock-model"
    assert SEEN["auth"] == "Bearer test-key"


def test_without_a_key_the_extractive_path_is_used(server, monkeypatch):
    monkeypatch.setenv("RAGQA_BASE_URL", server)
    monkeypatch.delenv("RAGQA_MODEL", raising=False)
    monkeypatch.delenv("RAGQA_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    answer = answer_question("من كتب المقدمة؟", HITS, client=OpenAICompatClient())
    assert answer.method == "extractive"
