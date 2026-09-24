"""Epic 7 / Story 38: the LLM client seam — hermetic, never touches a real Ollama.

The tests monkeypatch ``urllib.request.urlopen`` so a fake transport answers the
way the Ollama HTTP API does (or raises the way urllib does on a refused
connection / HTTP error), letting us assert the exact request the client would
send and how it reports backend failures. No network, no model.
"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from mockmate.config import Settings
from mockmate.llm import client as client_module
from mockmate.llm.client import LLMClient, LLMError, OllamaClient, build_client, get_client


class FakeResponse:
    """Duck-typed ``urlopen`` response with a ``status`` and a text body."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body

    def read(self) -> bytes:
        return self.body.encode("utf-8")

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc) -> bool:
        return False


class FakeTransport:
    """Captures the Request the client would have sent and returns a respone."""

    def __init__(self, response: FakeResponse | None = None) -> None:
        self.response = response if response is not None else FakeResponse(200, "{}")
        self.requests: list[urllib.request.Request] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> FakeResponse:
        self.requests.append(request)
        return self.response


def fake_settings(**overrides) -> Settings:
    base = {
        "ollama_host": "http://localhost:11434",
        "ollama_model": "qwen2.5:7b",
    }
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def transport(monkeypatch):
    fake = FakeTransport()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


def request_payload(request: urllib.request.Request) -> dict:
    return json.loads(request.data.decode("utf-8"))


def test_defaults_read_from_settings(monkeypatch):
    monkeypatch.setattr(
        client_module,
        "get_settings",
        lambda: fake_settings(ollama_host="http://ollama:8080/", ollama_model="llama"),
    )
    client = OllamaClient()
    assert client.host == "http://ollama:8080"
    assert client.model == "llama"


def test_posts_one_shot_generate_to_host(transport):
    transport.response = FakeResponse(200, json.dumps({"response": "spool"}))

    client = OllamaClient(host="http://localhost:11434", model="qwen2.5:7b")
    assert client.complete("prompt") == "spool"

    assert len(transport.requests) == 1
    request = transport.requests[0]
    assert request.full_url == "http://localhost:11434/api/generate"
    assert request.method == "POST"
    assert request.get_header("Content-type") == "application/json"

    payload = request_payload(request)
    assert payload == {
        "model": "qwen2.5:7b",
        "prompt": "prompt",
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 512},
    }


def test_includes_system_and_overrides_options(transport):
    transport.response = FakeResponse(200, json.dumps({"response": "ok"}))
    client = OllamaClient(host="http://localhost:11434", model="qwen2.5:7b")

    client.complete("p", system="be strict", temperature=0.8, max_tokens=128)

    payload = request_payload(transport.requests[0])
    assert payload["system"] == "be strict"
    assert payload["options"] == {"temperature": 0.8, "num_predict": 128}


@pytest.mark.parametrize("system", [None, "a system prompt"])
def test_system_key_only_present_when_given(transport, system):
    transport.response = FakeResponse(200, json.dumps({"response": "ok"}))
    client = OllamaClient(host="http://h", model="m")
    client.complete("p", system=system)
    payload = request_payload(transport.requests[0])
    assert ("system" in payload) == (system is not None)


def test_reports_unreachable_server_with_actionable_message(monkeypatch):
    def refusing(request, timeout):
        raise urllib.error.URLError(ConnectionRefusedError("connection refused"))

    monkeypatch.setattr(urllib.request, "urlopen", refusing)
    client = OllamaClient(host="http://localhost:11434", model="qwen2.5:7b")

    with pytest.raises(LLMError) as exc:
        client.complete("prompt")
    message = str(exc.value)
    assert "unreachable" in message
    assert "ollama serve" in message


def test_reports_http_error_with_server_message(monkeypatch):
    error_body = b'{"error": "model \\"qwen2.5:7b\\" not found, try pulling it first"}'

    def http_error(request, timeout):
        raise urllib.error.HTTPError(
            "http://localhost:11434/api/generate", 404, "Not Found", {}, io.BytesIO(error_body)
        )

    monkeypatch.setattr(urllib.request, "urlopen", http_error)
    client = OllamaClient(host="http://localhost:11434", model="qwen2.5:7b")

    with pytest.raises(LLMError) as exc:
        client.complete("prompt")
    message = str(exc.value)
    assert "HTTP 404" in message
    assert "not found" in message


def test_reports_empty_completion(transport):
    transport.response = FakeResponse(200, json.dumps({"response": ""}))
    client = OllamaClient(host="http://h", model="m")
    with pytest.raises(LLMError, match="empty completion"):
        client.complete("prompt")


def test_reports_malformed_body(transport):
    transport.response = FakeResponse(200, "not json at all")
    client = OllamaClient(host="http://h", model="m")
    with pytest.raises(LLMError, match="empty completion"):
        client.complete("prompt")


def test_build_client_returns_ollama_client(monkeypatch):
    monkeypatch.setattr(client_module, "get_settings", lambda: fake_settings())
    assert isinstance(build_client(), OllamaClient)
    assert isinstance(build_client(), LLMClient)


def test_build_client_injectable(monkeypatch):
    monkeypatch.setattr(client_module, "get_settings", lambda: fake_settings())
    overridden = build_client(host="http://other:9999", model="other:1b")
    assert isinstance(overridden, OllamaClient)
    assert overridden.host == "http://other:9999"
    assert overridden.model == "other:1b"


def test_get_client_is_cached(monkeypatch):
    monkeypatch.setattr(client_module, "get_settings", lambda: fake_settings())
    client_module.get_client.cache_clear()
    first = get_client()
    second = get_client()
    assert first is second
    assert isinstance(first, OllamaClient)
    client_module.get_client.cache_clear()
