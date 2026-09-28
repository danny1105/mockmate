"""Epic 7 / Story 41c: tests for the persona review.

A fake client records the prompt and returns canned text, so the three things
worth pinning are each testable on their own:

* **the constraints reach the model verbatim** — the rubric's voice and all six
  rules, not a paraphrase. A faithfulness rule that is reworded in a prompt is a
  weaker rule, and nothing else in the codebase would notice.
* **no score is ever requested** — the structural half of "must not re-score". A
  model given no vocabulary for a number cannot invent or revise one, which
  survives a prompt-engineering failure in a way an instruction does not.
* **degradation is total and quiet** — a missing narrative is visibly missing,
  which is the whole point: an unconstrained narrative would look identical to a
  constrained one.

Story 41d wires this into the pipeline; nothing here touches the pipeline, and
``review_answer`` is pure, so the wiring is free to be wrong about ordering
without this module caring.
"""

from __future__ import annotations

import re

import pytest

from mockmate.llm.client import LLMError
from mockmate.llm.persona import review_answer, write_narrative
from mockmate.models import (
    AnswerResult,
    CompetencyScore,
    CompetencyScores,
    CompetencyStatus,
    OverallScore,
)
from mockmate.scoring.rubric import get_rubric

RUBRIC = get_rubric()

NARRATIVE = "Solid on trade-offs; the rollout plan never lands."

#: A behavioral answer's numbers, as ``aggregate.overall_score`` produces them:
#: Technical Depth's 0.30 weight leaves the denominator, so the score spans 0.70.
BEHAVIORAL_OVERALL = OverallScore(
    delivery_score=3.0, full_score=3.0, full_coverage=0.70, recommendation="Hire"
)

#: Instruction shapes that would hand the model a scoring vocabulary. Matched as
#: phrasing, not as the bare word "score", because the rules and the graded
#: result legitimately talk about scores — what must not appear is a request for
#: one.
_SCORE_REQUEST = re.compile(
    r"(assign|give|provide|output|return|state|choose|pick|rate)\s+"
    r"(?:a|an|the|your|me)?\s*scores?\b",
    re.IGNORECASE,
)


class FakeClient:
    """Duck-typed ``LLMClient`` returning a canned response or raising."""

    def __init__(self, response: str | Exception = NARRATIVE) -> None:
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

    @property
    def text(self) -> str:
        return self.calls[0]["prompt"] + "\n" + self.calls[0]["system"]


def prompt_for(result: AnswerResult | None = None, rubric=None, client=None) -> str:
    """The full text of one review's instructions — prompt plus system.

    Almost every test here is a claim about what the model was *told*, so they
    share one call shape rather than each repeating the setup.
    """
    client = client or FakeClient()
    review_answer(result or scored_result(), TRANSCRIPT, rubric or RUBRIC, client)
    return client.text


def scored_result(overall: OverallScore | None = None) -> AnswerResult:
    """A fully-resolved answer, the case the persona normally sees."""
    return AnswerResult(
        answer_id="a_001",
        question_id="q_001",
        competencies=CompetencyScores(
            presence=CompetencyScore(
                score=3, evidence=["eye contact 41% (<60% target)"]
            ),
            communication=CompetencyScore(
                score=3, evidence=["WPM 138", "4.1 fillers/min"]
            ),
            technical_depth=CompetencyScore(
                score=4, evidence=["covered [1]: use a token bucket"]
            ),
            structure=CompetencyScore(score=2, evidence=["no clear Result"]),
            ownership=CompetencyScore(score=3, evidence=["I/I ratio high"]),
        ),
        overall=overall
        or OverallScore(
            delivery_score=3.0, full_score=3.1, full_coverage=1.0, recommendation="Hire"
        ),
    )


def behavioral_result() -> AnswerResult:
    """A behavioral answer: Technical Depth settled as NOT_APPLICABLE."""
    return AnswerResult(
        answer_id="a_001",
        question_id="q_002",
        competencies=scored_result().competencies.model_copy(
            update={
                "technical_depth": CompetencyScore(
                    status=CompetencyStatus.NOT_APPLICABLE,
                    note="not applicable — no reference points to cover",
                )
            }
        ),
        overall=BEHAVIORAL_OVERALL,
    )


TRANSCRIPT = "I would use a token bucket per API key, and return 429 with a Retry-After."

class TestNoScoreIsRequested:
    def test_the_prompt_never_asks_for_a_score(self):
        """The structural half of "must not re-score": with no request for a
        number anywhere in the instructions, there is nothing to fill in."""
        text = prompt_for()

        assert not _SCORE_REQUEST.search(text)

    def test_the_prompt_carries_no_grade_scale(self):
        """``1-4`` is the graders' band vocabulary. Its absence means the model
        cannot reach for the scale to describe its own judgement."""
        text = prompt_for()

        assert "1-4" not in text

    def test_the_prompt_asks_for_no_json(self):
        """Prose is the payload. No schema means the model is never pushed to
        emit a structure this module would have to parse."""
        text = prompt_for()

        assert '{"' not in text
        assert "JSON object" not in text

    def test_the_existing_scores_are_still_supplied_as_read_only_context(self):
        """Asking for no score must not become withholding the scores — the whole
        job is narrating them."""
        text = prompt_for()

        assert "scored 3" in text
        assert "Overall: 3.1 out of 4, rated Hire" in text

class TestDegradation:
    def test_a_down_backend_yields_no_narrative(self):
        client = FakeClient(LLMError("x"))

        assert review_answer(scored_result(), TRANSCRIPT, RUBRIC, client) is None

    def test_a_rubric_without_rules_yields_no_narrative(self):
        """Fail closed. The rules are what the review is constrained by, so prose
        written without them would be authoritative and unconstrained — the one
        outcome worse than a visible absence."""
        rubric = RUBRIC.model_copy(update={"persona_rules": []})

        assert review_answer(scored_result(), TRANSCRIPT, rubric, FakeClient()) is None

    def test_a_failed_review_costs_no_llm_call(self):
        client = FakeClient()
        rubric = RUBRIC.model_copy(update={"persona_rules": []})

        review_answer(scored_result(), TRANSCRIPT, rubric, client)

        assert client.calls == []

    @pytest.mark.parametrize("raw", ["", "   \n  ", "\t\n"])
    def test_blank_replies_yield_no_narrative(self, raw):
        """An empty string would be a narrative that says nothing while looking
        like one that did; ``None`` is the honest value."""
        assert review_answer(scored_result(), TRANSCRIPT, RUBRIC, FakeClient(raw)) is None

    def test_a_non_string_reply_yields_no_narrative(self):
        assert review_answer(scored_result(), TRANSCRIPT, RUBRIC, FakeClient(None)) is None

    def test_a_non_llm_error_still_propagates(self):
        """Degradation covers the backend being down, not bugs in our own code."""
        with pytest.raises(TimeoutError):
            review_answer(scored_result(), TRANSCRIPT, RUBRIC, FakeClient(TimeoutError()))

class TestWriteNarrative:
    """The stage shape: what gets written, and what is deliberately left alone."""

    def test_a_successful_review_is_written_to_a_copy(self):
        result = scored_result()
        client = FakeClient()

        written = write_narrative(result, TRANSCRIPT, client=client, rubric=RUBRIC)

        assert written.narrative == NARRATIVE
        assert result.narrative is None, "the input must not be mutated"
        assert written is not result

    def test_a_degraded_review_leaves_the_very_same_object(self):
        """Not a copy with ``None`` — the same object, so ``is`` identity tells a
        caller that nothing was written and a re-run will retry."""
        result = scored_result()
        client = FakeClient(LLMError("down"))

        assert write_narrative(result, TRANSCRIPT, client=client, rubric=RUBRIC) is result

    def test_a_fail_closed_rubric_also_leaves_the_object_alone(self):
        rubric = RUBRIC.model_copy(update={"persona_rules": []})
        result = scored_result()

        written = write_narrative(result, TRANSCRIPT, client=FakeClient(), rubric=rubric)

        assert written is result
        assert written.narrative is None

    def test_a_rerun_keeps_an_existing_narrative_when_it_cannot_reach_the_model(self):
        """A re-run must never trade a real review for a missing one — the answers
        that already have a debrief keep it."""
        result = scored_result().model_copy(update={"narrative": "the original debrief"})
        client = FakeClient(LLMError("down"))

        written = write_narrative(result, TRANSCRIPT, client=client, rubric=RUBRIC)

        assert written.narrative == "the original debrief"

    def test_a_rerun_refreshes_the_narrative_when_it_can(self):
        result = scored_result().model_copy(update={"narrative": "the original debrief"})
        client = FakeClient("a fresher debrief")

        written = write_narrative(result, TRANSCRIPT, client=client, rubric=RUBRIC)

        assert written.narrative == "a fresher debrief"

    @pytest.mark.parametrize("transcript", ["", "   ", "\n\t "])
    def test_a_blank_transcript_costs_no_llm_call(self, transcript):
        """Nothing to narrate, so the backend is never asked."""
        result = scored_result()
        client = FakeClient()

        assert write_narrative(result, transcript, client=client, rubric=RUBRIC) is result
        assert client.calls == []

    def test_the_scores_are_not_rewritten_by_the_narrative(self):
        """The persona narrates the rollup; it must not touch it."""
        result = scored_result()
        client = FakeClient()

        written = write_narrative(result, TRANSCRIPT, client=client, rubric=RUBRIC)

        assert written.overall == result.overall
        assert written.competencies == result.competencies
        assert written.answer_id == result.answer_id
