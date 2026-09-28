"""Epic 7 / Story 42b: the checker engine — verdict math and independence.

The checker is *calibration by subtraction*: an independent LLM re-grade of the
transcript against the rubric's own band tables, diffed against the pipeline's
authoritative scores, recorded without touching them. Pins the behavior — the
verdicts and signed diff, input-isolated prompts (no pipeline scores /
evidence / reference anchoring), Presence excluded, PENDING / NOT_APPLICABLE
skipped, and "never just-another-scorer" (own field, authoritative scores
byte-identical, dead backend or nothing-to-grade -> ``None``). Robustness
edges (garbage/out-of-range replies, missing band tables) land with the
story-42c ``write_checkers`` wiring.
"""

from __future__ import annotations

import json

import mockmate.llm.checker as checker_module
from mockmate.llm.checker import _parse_response, check_answer, write_checkers
from mockmate.llm.client import LLMError
from mockmate.models import (
    AnswerResult,
    CheckerReport,
    CompetencyCheck,
    CompetencyScore,
    CompetencyScores,
    CompetencyStatus,
    OverallScore,
)
from mockmate.scoring.rubric import Rubric


class FakeClient:
    """Duck-typed ``LLMClient``: one canned completion per call, or raises."""

    def __init__(self, response: str | Exception | list) -> None:
        self._response = response
        self.prompts: list[str] = []
        self.calls: list[dict] = []

    def complete(self, prompt, *, system=None, temperature=0.2, max_tokens=512) -> str:
        self.prompts.append(prompt)
        self.calls.append({"system": system, "temperature": temperature, "max_tokens": max_tokens})
        response = self._response.pop(0) if isinstance(self._response, list) else self._response
        if isinstance(response, Exception):
            raise response
        return response


def verdict(score: int, evidence: str = "canned: cites the transcript") -> str:
    return json.dumps({"score": score, "evidence": [evidence]})


def sample_rubric() -> Rubric:
    """Distinctive fake bands — tests assert they travel into prompts verbatim."""
    return Rubric(
        communication_signal="WPM, filler rate, long silences; run-on vs structured",
        communication_bands={1: "COMM BAND ONE: rambling", 2: "COMM BAND TWO: occasional silences",
                             3: "COMM BAND THREE: purposeful pauses",
                             4: "COMM BAND FOUR: crisp and easy to follow"},
        technical_depth_signal="specificity of technical claims",
        technical_depth_bands={1: "DEPTH BAND ONE: buzzwords without substance",
                               2: "DEPTH BAND TWO: surface-level correct",
                               3: "DEPTH BAND THREE: some trade-offs",
                               4: "DEPTH BAND FOUR: failure modes unprompted"},
        structure_signal="STAR adherence (Situation, Task, Action, Result)",
        structure_bands={1: "STRUCT BAND ONE: no arc", 2: "STRUCT BAND TWO: partial structure",
                         3: "STRUCT BAND THREE: clear arc", 4: "STRUCT BAND FOUR: tight stepwise"},
        ownership_signal='"I" vs "we" ratio',
        ownership_bands={1: "OWN BAND ONE: all we", 2: "OWN BAND TWO: mostly we",
                         3: "OWN BAND THREE: owns decisions",
                         4: "OWN BAND FOUR: drove key decisions"},
    )


TRANSCRIPT = "We shipped the migration to the new store; it handled the load without a hiccup."


def scored_result() -> AnswerResult:
    """A fully-scored answer — every re-checkable competency is SCORED, Presence too."""
    return AnswerResult(
        answer_id="a_001",
        question_id="q_001",
        competencies=CompetencyScores(
            presence=CompetencyScore(score=3, evidence=["eye contact 41% (<60% target)"]),
            communication=CompetencyScore(score=4, evidence=["WPM 138"]),
            technical_depth=CompetencyScore(score=3, evidence=["covered [1]: use a token bucket"]),
            structure=CompetencyScore(score=2, evidence=["no clear Result"]),
            ownership=CompetencyScore(score=3, evidence=["named a decision they drove"]),
        ),
        overall=OverallScore(delivery_score=3.4),
    )


def keys(report) -> list[str]:
    return [check.competency for check in report.checks]


class TestVerdictsAndDiff:
    def test_rechecks_every_scored_checkable_competency(self):
        client = FakeClient(verdict(3))

        report = check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        assert keys(report) == ["communication", "technical_depth", "structure", "ownership"]
        assert all(c.checker_score == 3 for c in report.checks)
        assert all(c.checker_evidence == ["canned: cites the transcript"] for c in report.checks)

    def test_diff_is_checker_minus_authoritative_with_agree_flag(self):
        client = FakeClient(verdict(1))  # vs scored_result() 4/3/2/3

        report = check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        by_key = {c.competency: c for c in report.checks}
        assert by_key["communication"].diff == -3 and not by_key["communication"].agree
        assert by_key["structure"].diff == -1 and not by_key["structure"].agree
        negative = FakeClient(verdict(4))
        down = check_answer(scored_result(), TRANSCRIPT, sample_rubric(), negative)
        assert {c.diff for c in down.checks} == {0, 1, 2}
        assert next(c for c in down.checks if c.competency == "communication").agree

    def test_disagreement_carries_a_flag_note(self):
        client = FakeClient(verdict(4))

        report = check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        by_key = {c.competency: c for c in report.checks}
        assert by_key["structure"].note == (
            "Structure / Problem-Solving: LLM reads 4 vs pipeline 2 (Δ+2)"
        )
        assert by_key["communication"].note is None  # 4 == 4: agreeing reads stay unflagged


class TestIndependence:
    def test_prompt_carries_the_band_table_verbatim_and_the_transcript(self):
        client = FakeClient(verdict(3))

        check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        prompt = client.prompts[0]  # communication
        assert "COMM BAND ONE: rambling" in prompt and "COMM BAND FOUR" in prompt
        assert "Signals to weigh: WPM, filler rate" in prompt and TRANSCRIPT in prompt

    def test_each_competency_is_graded_against_its_own_table_only(self):
        client = FakeClient(verdict(3))

        check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        assert len(client.prompts) == 4
        assert "STRUCT BAND ONE" in client.prompts[2] and "COMM BAND ONE" not in client.prompts[2]
        assert "COMM BAND ONE" in client.prompts[0] and "DEPTH BAND ONE" not in client.prompts[0]

    def test_no_pipeline_scores_or_evidence_leak_into_any_prompt(self):
        client = FakeClient(verdict(3))

        check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        leaks = ("eye contact 41%", "WPM 138", "token bucket", "no clear Result",
                 "named a decision", "pipeline")
        assert all(leak not in prompt for prompt in client.prompts for leak in leaks)

    def test_depth_is_not_re_anchored(self):
        """Unconstrained depth reads are the point — re-anchoring to reference points
        would make the checker the same grader as Story 40, not a second opinion."""
        client = FakeClient(verdict(3))

        check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        depth_prompt = client.prompts[1]
        assert "reference" not in depth_prompt and "token bucket" not in depth_prompt


class TestWhatIsCheckable:
    def test_presence_is_never_rechecked(self):
        client = FakeClient(verdict(3))

        report = check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        assert "presence" not in keys(report)
        assert len(client.prompts) == 4  # only the four transcript-gradable keys

    def test_pending_and_not_applicable_competencies_are_skipped(self):
        result = scored_result().model_copy(
            update={
                "competencies": scored_result().competencies.model_copy(
                    update={
                        "technical_depth": CompetencyScore(
                            status=CompetencyStatus.NOT_APPLICABLE,
                            note="no reference points to cover",
                        ),
                        "structure": CompetencyScore(note="LLM unavailable; pending"),
                    }
                )
            }
        )
        client = FakeClient(verdict(3))

        report = check_answer(result, TRANSCRIPT, sample_rubric(), client)

        assert keys(report) == ["communication", "ownership"]
        assert len(client.prompts) == 2


class TestDegradation:
    def test_a_down_backend_yields_no_calibration_data(self):
        client = FakeClient(LLMError("down"))

        report = check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        assert report is None
        assert len(client.prompts) == 4  # every check was attempted

    def test_the_authoritative_scores_are_byte_identical_after_a_run(self):
        result = scored_result()
        before = result.model_dump()
        client = FakeClient(verdict(2))

        report = check_answer(result, TRANSCRIPT, sample_rubric(), client)

        assert report is not None
        assert result.checker is None, "the checker must never attach its own field"
        assert result.model_dump() == before, "competencies/overall must be untouched"
        assert {c.competency: c for c in report.checks}["structure"].authoritative_score == 2

    def test_nothing_checkable_yields_none_without_a_call(self):
        result = AnswerResult(
            answer_id="a_001",
            question_id="q_001",
            competencies=CompetencyScores(),  # all five PENDING
            overall=OverallScore(),
        )
        client = FakeClient(verdict(3))

        report = check_answer(result, TRANSCRIPT, sample_rubric(), client)

        assert report is None
        assert client.prompts == []

    def test_garbage_for_one_competency_omits_only_that_check(self):
        client = FakeClient([verdict(4), verdict(4), "definitely not JSON", verdict(4)])

        report = check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        assert report is not None
        assert keys(report) == ["communication", "technical_depth", "ownership"]

    def test_an_out_of_range_score_omits_only_that_check(self):
        client = FakeClient(
            [verdict(4), verdict(4), json.dumps({"score": 7, "evidence": ["n/a"]}), verdict(4)]
        )

        report = check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        assert report is not None
        assert keys(report) == ["communication", "technical_depth", "ownership"]

    def test_a_missing_band_table_omits_that_competency_without_a_call(self):
        rubric = sample_rubric().model_copy(update={"communication_bands": {}})
        client = FakeClient(verdict(3))

        report = check_answer(scored_result(), TRANSCRIPT, rubric, client)

        assert report is not None
        assert keys(report) == ["technical_depth", "structure", "ownership"]
        assert "COMM BAND" not in " ".join(client.prompts)


class TestSharedEnvelope:
    def test_uses_the_shared_grader_envelope(self):
        client = FakeClient(verdict(3))

        check_answer(scored_result(), TRANSCRIPT, sample_rubric(), client)

        assert len(client.calls) == 4
        for call in client.calls:
            assert call["temperature"] == 0.1
            assert call["max_tokens"] == 256
            assert "JSON object" in call["system"]


class TestParseResponse:
    def test_parses_fenced_json(self):
        raw = '```json\n{"score": 3, "evidence": ["reaches a conclusion"]}\n```'
        assert _parse_response(raw) == (3, ["reaches a conclusion"])

    def test_accepts_a_whole_float_score(self):
        assert _parse_response('{"score": 3.0, "evidence": ["x"]}') == (3, ["x"])

    def test_a_score_without_evidence_is_unusable(self):
        assert _parse_response('{"score": 3}') is None
        assert _parse_response('{"score": 3, "evidence": []}') is None

    def test_out_of_range_is_unusable(self):
        assert _parse_response('{"score": 9, "evidence": ["x"]}') is None


class TestWriteCheckers:
    """Story 42c: the pipeline-stage wrapper — default engines, degrade to same object."""

    def test_copies_the_report_onto_the_answer(self, monkeypatch):
        client = FakeClient(verdict(2))
        monkeypatch.setattr(checker_module, "get_client", lambda: client)
        monkeypatch.setattr(checker_module, "get_rubric", sample_rubric)

        out = write_checkers(scored_result(), TRANSCRIPT)

        assert out is not scored_result()
        assert out.checker is not None
        assert {c.competency for c in out.checker.checks} == {
            "communication", "technical_depth", "structure", "ownership"
        }

    def test_blank_transcript_costs_no_call(self):
        result = scored_result()
        client = FakeClient(verdict(2))

        out = write_checkers(result, "   ", client=client, rubric=sample_rubric())

        assert out is result
        assert client.prompts == []

    def test_no_report_returns_the_same_object(self):
        result = AnswerResult(
            answer_id="a_001",
            question_id="q_001",
            competencies=CompetencyScores(),  # nothing SCORED to check
            overall=OverallScore(),
        )
        client = FakeClient(verdict(2))

        out = write_checkers(result, TRANSCRIPT, client=client, rubric=sample_rubric())

        assert out is result
        assert out.checker is None

    def test_a_report_already_carried_survives_a_down_backend(self):
        report = CheckerReport(
            checks=[CompetencyCheck(
                competency="structure", label="Structure / Problem-Solving",
                authoritative_score=2, checker_score=2, diff=0, agree=True,
            )]
        )
        result = scored_result().model_copy(update={"checker": report})
        client = FakeClient(LLMError("down"))

        out = write_checkers(result, TRANSCRIPT, client=client, rubric=sample_rubric())

        assert out is result
        assert out.checker is report
