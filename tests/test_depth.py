"""Epic 7 / Story 40b+c: reference-anchored Technical Depth grading + wiring.

Hermetic fake client (no network, no model) answering out-of-band with a canned
completion or an exception, over the *real* question-bank entries from
``data/questions/sample_senior_backend.json``: ``q_001`` (technical, five
reference points) and ``q_002`` (behavioral, none).

What these pin, in the order the story cares about:
- the grade is anchored — every reference point travels into the prompt, and the
  prompt forbids crediting a point from the model's own knowledge;
- the evidence is generated from the point numbers the model attributed and
  quotes the question bank, so no line can be something the model invented;
- a behavioral question gets a "not applicable" note and **no LLM call at all**;
- a reply that attributes nothing, or says nothing usable, stays pending —
  score=None, never a raise, never a fabricated number;
- the Story 40c ``score_depth`` stage is *idempotent and honest about pending*:
  a final verdict is written, a pending one is left absent so a re-run retries.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mockmate.interview.questions import QuestionBank
from mockmate.llm.client import LLMError
from mockmate.llm.depth import grade_technical_depth, score_depth
from mockmate.models import (
    AnswerMeta,
    CompetencyScore,
    CompetencyStatus,
    LLMContentScores,
    Question,
    TranscriptionResult,
)
from mockmate.scoring.rubric import Rubric

BANK = Path("data/questions")


class FakeClient:
    """Duck-typed ``LLMClient`` returning a canned response or raising."""

    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.prompts: list[str] = []
        self.calls: list[dict] = []

    def complete(self, prompt, *, system=None, temperature=0.2, max_tokens=512) -> str:
        self.prompts.append(prompt)
        self.calls.append(
            {"system": system, "temperature": temperature, "max_tokens": max_tokens}
        )
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def load_bank() -> tuple[Question, Question]:
    """The technical and the behavioral question, straight from the shipped bank."""
    entries = json.loads((BANK / "sample_senior_backend.json").read_text(encoding="utf-8"))
    by_id = {entry["id"]: Question.from_dict(entry) for entry in entries}
    return by_id["q_001"], by_id["q_002"]


def depth_rubric(
    signal: str | None = "DEPTH SIGNAL: specificity, trade-offs",
    bands: dict[int, str] | None = None,
) -> Rubric:
    """Distinctive fake bands — tests assert these travel into the prompt verbatim."""
    return Rubric(
        technical_depth_signal=signal,
        technical_depth_bands=(
            {
                1: "DEPTH BAND ONE: vague",
                2: "DEPTH BAND TWO: surface",
                3: "DEPTH BAND THREE: explains why",
                4: "DEPTH BAND FOUR: unprompted trade-offs",
            }
            if bands is None
            else bands
        ),
    )


def reply(covered: list, missed: list, score: int = 3) -> str:
    return json.dumps({"score": score, "covered": covered, "missed": missed})


def grade(response, question: Question, *, transcript: str = "the answer", rubric=None):
    """Grade ``question`` against a client answering ``response``; result + client."""
    client = FakeClient(response)
    result = grade_technical_depth(transcript, question, rubric or depth_rubric(), client)
    return result, client


def point(question: Question, index: int) -> str:
    """The expected evidence line for reference point ``index`` (1-based)."""
    return question.reference_points[index - 1]


@pytest.fixture
def technical() -> Question:
    """q_001: five reference points, the story's happy-path subject."""
    return load_bank()[0]


@pytest.fixture
def behavioral() -> Question:
    """q_002: no reference points — nothing to anchor a grade to."""
    return load_bank()[1]


@pytest.fixture
def bank() -> QuestionBank:
    return QuestionBank(questions=load_bank())


def answer_for(question: Question, text: str = "the answer") -> AnswerMeta:
    return AnswerMeta(
        answer_id="a_001",
        question_id=question.id,
        start_ts=0.0,
        end_ts=10.0,
        audio_path="/media/a_001.wav",
        video_path="/media/a_001.mp4",
        transcript=TranscriptionResult(text=text),
    )


class TestAnchoredGrading:
    def test_scores_from_attributed_coverage(self, technical):
        result, _ = grade(reply([1, 2, 3, 4, 5], [], 4), technical)

        assert result.score == 4
        assert "reference points" in (result.note or "")

    def test_evidence_quotes_the_question_bank_per_point(self, technical):
        result, _ = grade(reply([1, 2], [3]), technical)

        assert result.evidence == [
            f"covered [1]: {point(technical, 1)}",
            f"covered [2]: {point(technical, 2)}",
            f"missed [3]: {point(technical, 3)}",
        ]

    def test_model_supplied_prose_is_never_used_as_evidence(self, technical):
        """A model cannot smuggle a claim into the evidence: none is accepted."""
        response = json.dumps(
            {
                "score": 4,
                "covered": [1],
                "missed": [2, 3, 4, 5],
                "evidence": ["invented: knows Kafka internals"],
            }
        )

        result, _ = grade(response, technical)

        assert all("invented" not in line for line in result.evidence)
        assert len(result.evidence) == 5

    def test_prompt_carries_every_reference_point_and_the_rubric_bands(self, technical):
        _, client = grade(reply([1], [2, 3, 4, 5]), technical, transcript="the answer text")

        prompt = client.prompts[0]
        for index in range(1, len(technical.reference_points) + 1):
            assert f"[{index}] {point(technical, index)}" in prompt
        assert "DEPTH BAND ONE: vague" in prompt
        assert "DEPTH BAND FOUR: unprompted trade-offs" in prompt
        assert "DEPTH SIGNAL: specificity, trade-offs" in prompt
        assert technical.prompt in prompt
        assert technical.depth_notes in prompt
        assert "the answer text" in prompt

    def test_system_prompt_forbids_grading_beyond_the_points(self, technical):
        _, client = grade(reply([1], [2, 3, 4, 5]), technical)

        call = client.calls[0]
        assert "factually correct" in call["system"]  # omitted ⇒ missing, even if correct
        assert "your own knowledge" in call["system"]  # no knowledge beyond the list
        assert call["temperature"] == 0.1
        assert call["max_tokens"] == 256

    def test_band_signal_is_omitted_when_absent(self, technical):
        _, client = grade(reply([1], [2, 3, 4, 5]), technical, rubric=depth_rubric(None))

        assert "Signals the bands weigh" not in client.prompts[0]

    def test_partial_attribution_still_grades_but_says_so(self, technical):
        result, _ = grade(reply([1, 2], [3], 2), technical)

        assert result.score == 2
        assert "3 of 5 reference points" in (result.note or "")
        assert "partial attribution" in (result.note or "")

    def test_complete_attribution_does_not_claim_partiality(self, technical):
        result, _ = grade(reply([1], [2, 3, 4, 5]), technical)

        assert result.note == (
            "Technical Depth: LLM coverage of 5 reference points from the question bank"
        )


class TestNoReferencePoints:
    @pytest.mark.parametrize(
        "question, rubric",
        [
            pytest.param("behavioral", None, id="behavioral"),
            pytest.param("behavioral", Rubric(), id="behavioral-without-bands"),
            pytest.param("stripped", None, id="technical-with-points-stripped"),
        ],
    )
    def test_is_not_applicable_and_makes_no_call(self, technical, behavioral, question, rubric):
        """Bands missing is a *pending* reason, never a reason to invent a number."""
        subject = technical if question == "stripped" else behavioral
        if question == "stripped":
            subject = subject.model_copy(update={"reference_points": []})

        result, client = grade(reply([1], []), subject, rubric=rubric or depth_rubric())

        assert result.score is None
        assert result.evidence == []
        assert "not applicable" in (result.note or "")
        assert "pending" not in (result.note or "")
        assert client.prompts == []

    def test_not_applicable_is_typed_not_pending(self, behavioral):
        """Story 41b: the "no reference points" verdict is final, so it must carry
        NOT_APPLICABLE rather than the default PENDING — the full rollup treats
        them oppositely (renormalize vs withhold)."""
        result, _ = grade(reply([1], []), behavioral)

        assert result.score is None
        assert result.status is CompetencyStatus.NOT_APPLICABLE

    def test_a_bands_miss_on_a_pointed_question_is_pending(self, technical):
        """The two no-score paths are told apart by the *question*, not the rubric:
        points present + bands missing is pending (retryable), because the question
        still has something to cover. Only a question with no points is settled."""
        result, _ = grade(reply([1], []), technical, rubric=depth_rubric(bands={}))

        assert result.score is None
        assert result.status is CompetencyStatus.PENDING

    def test_stripping_the_points_makes_a_technical_question_not_applicable(
        self, technical
    ):
        """Losing its reference points is what makes it settled — the bands are
        irrelevant, since there is nothing left to cover them against."""
        result, _ = grade(
            reply([1], []), technical.model_copy(update={"reference_points": []})
        )

        assert result.status is CompetencyStatus.NOT_APPLICABLE


class TestMessyAttributions:
    def test_double_attribution_counts_as_covered_once(self, technical):
        result, _ = grade(reply([2], [1, 2, 3]), technical)

        assert result.evidence.count(f"covered [2]: {point(technical, 2)}") == 1
        assert all("missed [2]" not in line for line in result.evidence)

    def test_repeats_count_once_in_first_seen_order(self, technical):
        result, _ = grade(reply([3, 1, 3], []), technical)

        assert result.evidence == [
            f"covered [3]: {point(technical, 3)}",
            f"covered [1]: {point(technical, 1)}",
        ]

    @pytest.mark.parametrize("junk", [0, 6, -1, True, None, "two", [3], {}])
    def test_out_of_range_and_non_numeric_entries_are_dropped(self, technical, junk):
        response = '{"score": 3, "covered": [%s, 1], "missed": []}' % json.dumps(junk)

        result, _ = grade(response, technical)

        assert result.evidence == [f"covered [1]: {point(technical, 1)}"]
        assert "of 5 reference points" in (result.note or "")

    def test_all_missed_is_a_grade_not_a_failure(self, technical):
        result, _ = grade(reply([], [1, 2, 3, 4, 5], 1), technical)

        assert result.score == 1
        assert all(line.startswith("missed [") for line in result.evidence)


class TestDegradation:
    @pytest.mark.parametrize(
        "rubric",
        [
            pytest.param(Rubric(), id="no-bands"),
            pytest.param(
                Rubric(technical_depth_bands={1: "a", 2: "b", 3: "c"}), id="partial-bands"
            ),
        ],
    )
    def test_bands_absent_is_pending(self, technical, rubric):
        result, client = grade(reply([1], []), technical, rubric=rubric)

        assert result.score is None
        assert "bands missing" in (result.note or "")
        assert client.prompts == []

    def test_server_unavailable_is_pending(self, technical):
        result, _ = grade(LLMError("down"), technical)

        assert result.score is None
        assert "unavailable" in (result.note or "")
        assert result.evidence == []

    @pytest.mark.parametrize(
        "raw",
        [
            "definitely not JSON",
            '{"covered": [1], "missed": []}',  # no score
            '{"score": 9, "covered": [1], "missed": []}',  # outside the 1-4 scale
            '{"score": 2.5, "covered": [1], "missed": []}',  # no band to round to
            '{"score": 3, "covered": [], "missed": []}',  # attributes nothing
            '{"score": 3}',  # no attribution at all
        ],
    )
    def test_unusable_replies_are_pending(self, technical, raw):
        result, _ = grade(raw, technical)

        assert result.score is None
        assert result.evidence == []
        assert "unparseable" in (result.note or "")


class TestScoreDepthStage:
    """Story 40c: the pipeline stage — writes final verdicts, retries pending ones."""

    def test_writes_a_scored_verdict(self, technical, bank):
        client = FakeClient(reply([1, 2, 3, 4, 5], [], 4))

        updated = score_depth(
            answer_for(technical), client=client, rubric=depth_rubric(), bank=bank
        )

        assert updated.llm_content is not None
        assert updated.llm_content.technical_depth.score == 4
        assert answer_for(technical).llm_content is None  # original untouched

    def test_preserves_structure_and_ownership(self, technical, bank):
        meta = answer_for(technical).model_copy(
            update={
                "llm_content": LLMContentScores(
                    structure=CompetencyScore(score=3),
                    ownership=CompetencyScore(score=2),
                )
            }
        )
        client = FakeClient(reply([1], [2, 3, 4, 5]))

        updated = score_depth(meta, client=client, rubric=depth_rubric(), bank=bank)

        assert updated.llm_content.structure.score == 3
        assert updated.llm_content.ownership.score == 2
        assert updated.llm_content.technical_depth.score == 3

    def test_behavioral_not_applicable_is_written_and_never_retried(self, behavioral, bank):
        client = FakeClient(reply([1], []))

        updated = score_depth(
            answer_for(behavioral), client=client, rubric=depth_rubric(), bank=bank
        )

        assert updated.llm_content.technical_depth.score is None
        assert "not applicable" in (updated.llm_content.technical_depth.note or "")

    def test_pending_is_left_absent_so_a_rerun_retries(self, technical, bank):
        """A down server must not burn the stage: the field stays absent."""
        client = FakeClient(LLMError("down"))

        updated = score_depth(
            answer_for(technical), client=client, rubric=depth_rubric(), bank=bank
        )

        assert updated.llm_content is None

    def test_garbage_reply_is_left_absent_so_a_rerun_retries(self, technical, bank):
        client = FakeClient("not json at all")

        updated = score_depth(
            answer_for(technical), client=client, rubric=depth_rubric(), bank=bank
        )

        assert updated.llm_content is None

    def test_skips_without_a_transcript(self, technical, bank):
        meta = answer_for(technical).model_copy(update={"transcript": None})
        client = FakeClient(reply([1], []))

        updated = score_depth(meta, client=client, rubric=depth_rubric(), bank=bank)

        assert updated.llm_content is None
        assert client.prompts == []

    def test_unknown_question_is_left_alone(self, technical, bank):
        """No reference points to anchor to: no call, no fabricated verdict."""
        meta = answer_for(technical).model_copy(update={"question_id": "q_does_not_exist"})
        client = FakeClient(reply([1], []))

        updated = score_depth(meta, client=client, rubric=depth_rubric(), bank=bank)

        assert updated.llm_content is None
        assert client.prompts == []

