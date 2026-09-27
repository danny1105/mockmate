"""Epic 7 / Story 40a: tests for the shared LLM-grader plumbing.

The three functions every grader (Stories 39–42) depends on, exercised directly
rather than through one of them: a fake client records the options and returns a
canned string (or raises), so the sampling envelope, the tolerance to the shapes
small models actually emit, and the rubric's 1–4 rule are each pinned on their
own. Story 39's own tests stay in ``test_review.py`` and must keep passing
unmodified — that is what makes this a refactor rather than a change.
"""

from __future__ import annotations

import pytest

from mockmate.llm.client import LLMError
from mockmate.llm.grader import extract_json_object, grade, score_from


class FakeClient:
    """Duck-typed ``LLMClient`` returning a canned response or raising."""

    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.calls: list[dict] = []

    def complete(self, prompt, *, system=None, temperature=0.2, max_tokens=512) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "system": system,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class TestExtractJsonObject:
    def test_plain_object(self):
        assert extract_json_object('{"score": 3}') == {"score": 3}

    def test_fenced_json(self):
        assert extract_json_object('```json\n{"score": 3}\n```') == {"score": 3}

    def test_fence_without_language_tag(self):
        assert extract_json_object('```\n{"score": 3}\n```') == {"score": 3}

    def test_prose_around_the_object(self):
        raw = 'Here is my grade:\n{"score": 2, "evidence": ["vague"]}\nHope that helps.'

        assert extract_json_object(raw) == {"score": 2, "evidence": ["vague"]}

    def test_takes_the_first_object_span_inside_a_wrapper(self):
        """A model that wraps its reply in an array still gets read."""
        assert extract_json_object('[{"score": 3}]') == {"score": 3}

    @pytest.mark.parametrize("raw", ["[1, 2, 3]", "[]"])
    def test_array_without_an_object_is_none(self, raw):
        assert extract_json_object(raw) is None

    @pytest.mark.parametrize("raw", ["", "   ", "definitely not JSON", '{"score": 3', "{,}"])
    def test_unusable_payloads_are_none(self, raw):
        assert extract_json_object(raw) is None

    def test_json_string_is_not_an_object(self):
        assert extract_json_object('"just a string"') is None


class TestScoreFrom:
    @pytest.mark.parametrize("raw,expected", [(1, 1), (2, 2), (3, 3), (4, 4), (2.0, 2), (4.0, 4)])
    def test_accepts_the_whole_scale(self, raw, expected):
        assert score_from({"score": raw}) == expected

    @pytest.mark.parametrize("raw", [0, 5, -1, 99, 2.5, 3.7, "3", None, [3], {"score": 3}])
    def test_unusable_scores_are_none(self, raw):
        assert score_from({"score": raw}) is None

    def test_missing_score_is_none(self):
        assert score_from({"evidence": ["nothing scored"]}) is None


class TestGrade:
    def test_returns_the_completion_text(self):
        client = FakeClient('{"score": 3}')

        assert grade(client, "grade this", system="be strict") == '{"score": 3}'

    def test_passes_prompt_and_system_through(self):
        client = FakeClient("ok")

        grade(client, "the prompt", system="the system")

        assert client.calls[0]["prompt"] == "the prompt"
        assert client.calls[0]["system"] == "the system"

    def test_uses_the_shared_grading_options(self):
        client = FakeClient("ok")

        grade(client, "p", system="s")

        call = client.calls[0]
        assert call["temperature"] == 0.1
        assert call["max_tokens"] == 256

    def test_the_envelope_can_be_widened_per_caller(self):
        """Story 41c's persona writes a paragraph rather than a score, and widens
        the budget here instead of calling ``client.complete`` itself — bypassing
        this seam is the per-call-site drift this function exists to prevent."""
        client = FakeClient("ok")

        grade(client, "p", system="s", max_tokens=512)

        call = client.calls[0]
        assert call["max_tokens"] == 512
        assert call["temperature"] == 0.1  # unchanged default, not a second guess

    def test_temperature_can_be_overridden_too(self):
        client = FakeClient("ok")

        grade(client, "p", system="s", temperature=0.7, max_tokens=64)

        call = client.calls[0]
        assert call["temperature"] == 0.7
        assert call["max_tokens"] == 64

    def test_llm_error_degrades_to_none_instead_of_raising(self):
        assert grade(FakeClient(LLMError("down")), "p", system="s") is None

    def test_other_errors_still_propagate(self):
        with pytest.raises(TimeoutError):
            grade(FakeClient(TimeoutError("hung")), "p", system="s")
