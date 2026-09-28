"""Epic 7 / Story 41c: tests for the persona review.

A fake client records the prompt and returns canned text, so the five things
worth pinning are each testable on their own:

* **the constraints reach the model verbatim** — the rubric's voice and all six
  rules, not a paraphrase. A faithfulness rule that is reworded in a prompt is a
  weaker rule, and nothing else in the codebase would notice.
* **the graded result is rendered in full** — all five competencies in all three
  states, the evidence under each, and a rollup that says when its number spans
  only part of the rubric.
* **the envelope on the wire** — 512 tokens at the shared grading temperature.
* **no score is ever requested** — the structural half of "must not re-score". A
  model given no vocabulary for a number cannot invent or revise one, which
  survives a prompt-engineering failure in a way an instruction does not.
* **degradation is total and quiet** — a missing narrative is visibly missing,
  which is the whole point: an unconstrained narrative would look identical to a
  constrained one.

The prompt-shape groups were cut from Story 41c for the line cap and landed with
ISSUE-6; they read the *raw* user prompt, so a constraint cannot satisfy a test
from the system prompt instead.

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
from mockmate.scoring.rubric import Rubric, get_rubric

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


def raw_prompt(result: AnswerResult | None = None, rubric=None, client=None) -> str:
    """Just the user prompt of one review, as the client received it.

    Separate from :func:`prompt_for` because a claim about *where* the rubric's
    constraints sit is not the same claim as a claim about their wording: the
    system prompt is its own string, and a rule that leaked into it would satisfy
    a text-only assertion while no longer being part of the prompt under test.
    """
    client = client or FakeClient()
    review_answer(result or scored_result(), TRANSCRIPT, rubric or RUBRIC, client)
    return client.calls[0]["prompt"]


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


def with_competencies(**updates: CompetencyScore) -> AnswerResult:
    """``scored_result()`` with named competencies replaced, the rest untouched."""
    return scored_result().model_copy(
        update={"competencies": scored_result().competencies.model_copy(update=updates)}
    )


#: Constraint text that appears nowhere in ``docs/rubric.md``, so a passing test
#: can only mean the prompt echoed *these* strings. The punctuation is deliberate
#: — curly quotes and an em dash, neither of which the loader produces today — so a
#: builder that normalized or re-wrapped the text would mangle what it copies.
SENTINEL_VOICE = "SENTINEL VOICE — a debrief in the “SENTINEL” register, no filler."
SENTINEL_RULES = (
    "SENTINEL RULE ONE: never invent a SENTINEL fact.",
    "SENTINEL RULE TWO: never re-rank a SENTINEL score; cite its evidence line.",
    "SENTINEL RULE THREE: say when a SENTINEL competency did not apply.",
)


def sentinel_rubric(voice: str | None = SENTINEL_VOICE, rules: tuple = SENTINEL_RULES) -> Rubric:
    """The shipped rubric with its constraints swapped for the sentinels."""
    return RUBRIC.model_copy(update={"persona_voice": voice, "persona_rules": list(rules)})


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

class TestVerbatimConstraints:
    """The rubric's constraints reach the model as the rubric wrote them.

    ``docs/rubric.md`` is where the reviewer is told what it may not do, and
    ``_persona_prompt`` interpolates those strings rather than restating them: a
    paraphrase of a faithfulness constraint is a weaker constraint. The sentinel
    cases pin the half a wording check cannot see — that the prompt is *wired* to
    the rubric. A builder disconnected from it and falling back to a hardcoded copy
    of the shipped six would pass "are the six shipped rules present", so the
    one-rule sentinel is the test that catches it.
    """

    def test_the_voice_reaches_the_prompt_as_one_whole_line(self):
        assert f"Voice: {RUBRIC.persona_voice}" in raw_prompt().splitlines()

    @pytest.mark.parametrize(
        "rule",
        RUBRIC.persona_rules,
        ids=[f"rule{index}" for index in range(1, len(RUBRIC.persona_rules) + 1)],
    )
    def test_every_rule_reaches_the_prompt_as_one_whole_bullet(self, rule):
        """Line-exact on purpose: a re-wrapped, re-indented or re-worded rule is
        no longer the rule the rubric wrote, and this is where that would show."""
        assert f"- {rule}" in raw_prompt().splitlines()

    def test_the_prompt_carries_exactly_the_rules_the_rubric_supplied(self):
        """Counted, not just matched: a dropped rule is a silently weakened
        constraint, and a duplicated block would double-weight another one."""
        lines = raw_prompt().splitlines()

        assert lines.count("Rules you must not break:") == 1
        assert sum(line.startswith("- ") for line in lines) == len(RUBRIC.persona_rules)

    def test_arbitrary_voice_and_rules_are_passed_through_untouched(self):
        """Whatever the loader returned, word for word and once each — so the
        prompt echoes this rubric rather than any string it happens to know."""
        prompt = raw_prompt(rubric=sentinel_rubric())

        assert prompt.count(SENTINEL_VOICE) == 1
        for rule in SENTINEL_RULES:
            assert prompt.count(rule) == 1

    def test_a_short_rule_list_is_not_padded_from_a_hardcoded_copy(self):
        """The tamper case, and the reason ISSUE-6 was worth an issue: one rule
        in, one rule out, and not a single shipped rule in the prompt."""
        prompt = raw_prompt(rubric=sentinel_rubric(rules=SENTINEL_RULES[:1]))

        assert f"- {SENTINEL_RULES[0]}" in prompt.splitlines()
        assert sum(line.startswith("- ") for line in prompt.splitlines()) == 1
        for rule in RUBRIC.persona_rules:
            assert rule not in prompt

    def test_the_constraints_precede_the_material_they_govern(self):
        """Rules placed after the scores read as commentary on them rather than as
        limits on the answer, which is a different instruction to a 7B model. All
        four anchors are content, not builder labels, so rewording a label does
        not break a claim that is only about order."""
        prompt = raw_prompt()

        assert (
            prompt.index(RUBRIC.persona_voice)
            < prompt.index(RUBRIC.persona_rules[0])
            < prompt.index("eye contact 41% (<60% target)")
            < prompt.index(TRANSCRIPT)
        )

class TestGradedResultRendering:
    """All five competencies, in all three states, as the reviewer reads them.

    Rule 4 obliges the narrative to *say* when a competency did not apply or could
    not be scored, so the absent ones have to be in the prompt — the model has
    nothing to mention what it was never shown.
    """

    def test_all_five_are_named_even_when_only_one_scored(self):
        result = scored_result().model_copy(
            update={"competencies": CompetencyScores(presence=CompetencyScore(score=3))}
        )
        lines = raw_prompt(result).splitlines()

        for label in (
            "Presence / Confidence",
            "Communication Clarity",
            "Technical Depth",
            "Structure / Problem-Solving",
            "Ownership / Seniority",
        ):
            assert any(line.startswith(f"{label} — ") for line in lines)

    def test_a_scored_competency_shows_its_number(self):
        assert "Presence / Confidence — scored 3" in raw_prompt().splitlines()

    def test_a_not_applicable_competency_reads_as_not_applicable(self):
        assert "Technical Depth — not applicable" in raw_prompt(behavioral_result()).splitlines()

    def test_a_pending_competency_reads_as_not_scored(self):
        """Pending is an open question a re-run may still answer, so it must not
        borrow the settled "not applicable" wording."""
        result = with_competencies(ownership=CompetencyScore(note="LLM unavailable; pending"))

        assert "Ownership / Seniority — not scored" in raw_prompt(result).splitlines()

    def test_the_two_unscored_states_are_never_interchanged(self):
        """Both states on one prompt, so neither wording can quietly stand in for
        the other: a verdict that was never reached must not be implied."""
        result = with_competencies(
            technical_depth=CompetencyScore(status=CompetencyStatus.NOT_APPLICABLE),
            ownership=CompetencyScore(),
        )
        lines = raw_prompt(result).splitlines()

        assert "Technical Depth — not applicable" in lines
        assert "Ownership / Seniority — not scored" in lines
        assert "Technical Depth — not scored" not in lines
        assert "Ownership / Seniority — not applicable" not in lines

    def test_every_evidence_line_travels_with_its_competency(self):
        """The narrative is grounded in these lines; one the model cannot see is a
        claim it is asked to make without its source."""
        result = scored_result()
        lines = raw_prompt(result).splitlines()

        evidence = [
            item
            for competency in result.competencies.model_dump().values()
            for item in competency["evidence"]
        ]
        assert evidence, "the fixture must carry evidence for this to mean anything"
        for item in evidence:
            assert f"  {item}" in lines

class TestOverallLine:
    """The rollup, worded so a partial verdict cannot read as a whole one."""

    def test_a_partial_coverage_overall_states_that_it_scored_a_subset(self):
        """A behavioral answer's 0.70 coverage is a real score over four of the
        five competencies. Without the subset clause it reads as a full-rubric
        verdict, which is the one thing the coverage number exists to prevent."""
        assert (
            "Overall: 3.0 out of 4, rated Hire (scored over 70% of the rubric — "
            "some competencies did not apply)" in raw_prompt(behavioral_result()).splitlines()
        )

    def test_a_full_coverage_overall_claims_no_subset(self):
        lines = raw_prompt().splitlines()

        assert "Overall: 3.1 out of 4, rated Hire" in lines
        assert not [line for line in lines if "scored over" in line]
        assert not [line for line in lines if "did not apply" in line]

    def test_an_overall_that_never_rolled_up_reports_no_rating(self):
        """A pending competency withholds the number entirely. ``delivery-only`` is
        a UI default rather than a verdict, so it must not reach the model as one."""
        result = scored_result().model_copy(update={"overall": OverallScore(delivery_score=3.0)})
        lines = raw_prompt(result).splitlines()

        assert "Overall: not fully scored yet, so no overall rating" in lines
        assert not [line for line in lines if "out of 4" in line]
        assert not [line for line in lines if "delivery-only" in line]

class TestClientContract:
    """The envelope the persona call actually puts on the wire."""

    def test_the_call_widens_the_token_budget_and_keeps_the_shared_temperature(self):
        """512 against the grader's 256 default — a paragraph, not a score — while
        staying at the shared 0.1, because a narrative that must agree with scores
        it was handed has more to lose from a varied retelling than a clipped one.
        Comparing both is what makes this a contract rather than a preference."""
        client = FakeClient()

        review_answer(scored_result(), TRANSCRIPT, RUBRIC, client)

        assert client.calls[0]["max_tokens"] == 512
        assert client.calls[0]["temperature"] == 0.1

    def test_the_review_is_a_single_completion(self):
        """One answer, one debrief. A second call would be a second, unreviewed
        attempt at the same narrative."""
        client = FakeClient()

        review_answer(scored_result(), TRANSCRIPT, RUBRIC, client)

        assert len(client.calls) == 1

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
