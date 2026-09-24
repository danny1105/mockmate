"""Epic 7 / Story 38: the LLM client seam — a swappable interface to a hosted model.

High-level code depends on the :class:`LLMClient` abstraction, never on a
concrete backend (dependency inversion): Stories 39–42 score and review against
the narrow ``complete`` method, and a hosted model later swaps in as a second
implementation behind the same interface — zero caller changes. Mirrors how
``pipeline`` talks to the ``LLMClient`` instance the way ``perception.*`` hide
faster-whisper / mediapipe behind their own modules.

Transport only by design (interface segregation): no prompt-building and no
structured-output parsing lives here. Each scoring story builds its own prompt
and parses its own response; this module only turns ``(prompt, options)`` into
one plain-text completion string, or raises :class:`LLMError` when the backend
is unreachable or answers with an error.

The default backend is ``OllamaClient``: the local Ollama HTTP API, configured
by ``OLLAMA_HOST`` / ``OLLAMA_MODEL`` in ``.env.example`` (over HTTP — no pip
dependency, per ``pyproject.toml``). :func:`build_client` is the pure, injectable
factory (unit-testable); :func:`get_client` is the cached process-wide
accessor mirroring ``get_settings`` / ``get_rubric``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from functools import lru_cache

from mockmate.config import Settings, get_settings

#: Request timeout for one Ollama completion. Generous on purpose: the model
#: binary is often cold-loaded on the first call of a session (~seconds on M2).
_REQUEST_TIMEOUT_S = 120

_UNREACHABLE_MESSAGE = (
    "Ollama server unreachable (check OLLAMA_HOST). Is the Ollama server running? "
    "Start it with `ollama serve` (or `brew services start ollama`) and retry."
)


class LLMError(Exception):
    """The LLM backend is unreachable, returned an HTTP error, or produced no usable text."""


class LLMClient(ABC):
    """Narrow interface for a hosted completion model behind MockMate.

    ``complete`` returns the model's answer to ``prompt`` as plain text. Each
    :class:`LLMClient` implementation owns its own transport (URL scheme, auth,
    payload shape); callers depend only on this method.
    """

    @abstractmethod
    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        """Return the model's completion for ``prompt`` as plain text.

        ``system`` is optional model-context prose; ``temperature`` defaults low
        (0.2) so Stories 39–42 get reproducible scores rather than creative ones;
        ``max_tokens`` caps the length of the completion.
        """


class OllamaClient(LLMClient):
    """A :class:`LLMClient` that talks to the local Ollama HTTP API.

    One-shot generation (``stream: false``) against ``{host}/api/generate``.
    ``host`` / ``model`` default to ``OLLAMA_HOST`` / ``OLLAMA_MODEL`` from
    ``Settings``; failures surface as :class:`LLMError` with an actionable hint
    (the server is unreachable, the model is not pulled, or no text came back).
    """

    def __init__(self, host: str | None = None, model: str | None = None) -> None:
        settings: Settings = get_settings()
        self.host = (host or settings.ollama_host).rstrip("/")
        self.model = model or settings.ollama_model

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if system is not None:
            payload["system"] = system

        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=_REQUEST_TIMEOUT_S) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            server_error = _extract_error(exc.read().decode("utf-8", errors="replace"))
            raise LLMError(
                f"Ollama returned HTTP {exc.code}: {server_error} "
                f"(check OLLAMA_MODEL is pulled with `ollama pull`)"
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMError(_UNREACHABLE_MESSAGE) from exc

        text = _extract_response(body)
        if not text:
            raise LLMError("Ollama returned an empty completion.")
        return text


def _extract_response(body: str) -> str:
    """The ``response`` field of a ``/api/generate`` JSON body, or ``""``."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return ""
    return data.get("response", "")


def _extract_error(body: str) -> str:
    """The server's ``error`` field if present, else a trimmed raw body."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return body.strip()[:200] or "(no error body)"
    error = data.get("error")
    return error if isinstance(error, str) and error else "(no error body)"


def build_client(host: str | None = None, model: str | None = None) -> LLMClient:
    """Pure factory: an :class:`OllamaClient` reading the settings it is handed.

    ``host`` / ``model`` default to the process-wide ``Settings`` (test seam:
    inject either to avoid touching config / the network).
    """
    return OllamaClient(host=host, model=model)


@lru_cache(maxsize=1)
def get_client() -> LLMClient:
    """Process-wide client from the configured ``OLLAMA_HOST`` / ``OLLAMA_MODEL``."""
    return build_client()
