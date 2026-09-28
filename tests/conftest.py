"""Suite-wide guarantee: no test reaches a real Ollama by omission (ISSUE-7).

Every Epic 7 stage defaults its client to the cached
:func:`mockmate.llm.client.get_client` when a caller passes none, so a test that
forgets ``llm_client=`` does not fail — it silently makes a **real** request to
whatever Ollama is running on the developer's machine, making results depend on
local state and roughly doubling the suite's wall-clock for model I/O that asserts
nothing. The hole was invisible precisely because the tests passed either way.

The fix is structural rather than per-test: this autouse fixture patches the
``get_client`` name in every LLM module that holds one, so the *default* is
offline. A test that omits a client gets a canned success — the same path it takes
against a live server, minus the network — rather than a raise, because silently
converting success-path tests into degradation-path tests would change what the
suite exercises (a scope change disguised as a test fix). Two properties keep this
from rotting: the fixture patches by *scanning* ``mockmate.llm``, so a new LLM
module is covered the day it lands (``test_llm_isolation`` re-derives the same
invariant independently and fails if one slips through); and reaching a real
backend is opt-**in** via ``@pytest.mark.real_llm``, never the default.

The fake keys on the **graders' protocol** (``"JSON object"`` in the system
prompt) rather than on the persona's wording, so a reworded prompt keeps working
and a future JSON-shaped grader is served automatically. The seam is the module
attribute, not ``client.get_client`` itself: the three modules each hold their
own name via ``from ... import``, and ``test_llm_client.py`` legitimately
exercises the real cached accessor.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
from types import ModuleType

import pytest

import mockmate.llm as llm_package
from mockmate.llm import client as llm_client_module

#: Phrase the graders use to ask for a JSON verdict (Story 39/40 system prompts).
#: The persona asks for prose and never says this, so the two are told apart
#: without depending on either one's exact wording.
_JSON_REQUEST = "JSON object"

#: One reply that satisfies every grader: Story 39's score+evidence shape and
#: Story 40's coverage attribution, so a single fake serves all three stages.
#: ``covered``/``missed`` partition the shipped q_001's five reference points.
BAND_REPLY = json.dumps({
    "score": 3,
    "evidence": ["canned: names a decision they drove"],
    "covered": [1],
    "missed": [2, 3, 4, 5],
})

NARRATIVE = "Canned offline debrief; the real model is never called in tests."


class OfflineLLMClient:
    """Duck-typed ``LLMClient`` answering in kind, and recording what it was asked.

    Answers on the shape the caller requested — a JSON verdict to a grader, prose
    to the persona — so an offline run exercises the same parsing and degradation
    branches a live one would, and returns a *usable* reply rather than raising:
    these are success-path tests, and a fake that failed would quietly move them
    onto the degradation path instead.
    """

    def __init__(self, response: str | None = None) -> None:
        self.response = response
        self.calls: list[dict] = []

    @property
    def prompts(self) -> list[str]:
        return [call["prompt"] for call in self.calls]

    def complete(self, prompt, *, system=None, temperature=0.2, max_tokens=512) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "system": system or "",
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.response is not None:
            return self.response
        return BAND_REPLY if _JSON_REQUEST in (system or "") else NARRATIVE


def llm_client_consumers() -> list[ModuleType]:
    """Every ``mockmate.llm`` module *consuming* ``get_client`` (the package included).

    Discovered by scanning rather than hardcoded, so a module added later is
    covered without editing this file — and, if it is somehow missed, fails
    ``test_llm_isolation``'s invariant instead of quietly reaching the network.
    Excludes ``client.py``, the definition site: patching the accessor itself
    would fake the test that verifies it is cached and process-wide.
    """
    modules = [llm_package]
    for info in pkgutil.iter_modules(llm_package.__path__):
        modules.append(importlib.import_module(f"{llm_package.__name__}.{info.name}"))
    return [
        module
        for module in modules
        if module is not llm_client_module and hasattr(module, "get_client")
    ]


@pytest.fixture(autouse=True)
def offline_llm(monkeypatch, request) -> OfflineLLMClient:
    """Point every LLM module's default client at an offline fake.

    Autouse on purpose: the failure this prevents is an *omission*, and a fix
    that only covers the tests known to omit a client leaves the next omission
    wide open. A fresh fake per test, so recorded calls never leak between them.
    """
    if request.node.get_closest_marker("real_llm"):
        return OfflineLLMClient()  # untouched: the opt-in path, see the module docstring
    fake = OfflineLLMClient()
    for module in llm_client_consumers():
        monkeypatch.setattr(module, "get_client", lambda: fake)
    return fake
