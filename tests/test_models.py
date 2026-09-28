"""Epic 1 / Story 2: data-model tests.

Validates the three persisted shapes against the AGENTS.md question-bank schema and
the rubric.md output contract.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from mockmate.models import (
    AnswerMeta,
    AnswerResult,
    BodyMetrics,
    CheckerReport,
    CompetencyCheck,
    CompetencyScore,
    CompetencyScores,
    CompetencyStatus,
    FrameLandmarks,
    Landmark,
    OverallScore,
    Question,
    RawClip,
    Session,
    SessionStatus,
)

SAMPLE = Path("data/questions/sample_senior_backend.json")
CONTRACT_COMPETENCIES = {"presence", "communication", "technical_depth", "structure", "ownership"}

#: A behavioral answer's coverage: Technical Depth's 0.30 weight leaves the denominator.
BEHAVIORAL_COVERAGE = 0.70


def sample_questions() -> list[Question]:
    return [Question.from_dict(q) for q in json.loads(SAMPLE.read_text())]


class TestQuestion:
    def test_loads_sample_bank(self):
        questions = sample_questions()
        assert len(questions) == 2
        q = questions[0]
        assert q.id == "q_001"
        assert q.role == "senior_backend"
        assert q.topic == "system_design"
        assert q.reference_points and q.depth_notes

    def test_behavioral_question_allows_empty_reference_points(self):
        q = sample_questions()[1]
        assert q.topic == "behavioral"
        assert q.reference_points == []
        assert q.depth_notes

    def test_roundtrips_through_dict(self):
        q = sample_questions()[0]
        assert Question.from_dict(q.to_dict()) == q

    def test_requires_agents_schema_fields(self):
        with pytest.raises(ValidationError):
            Question.from_dict({"id": "q_x", "prompt": "Say something."})

    def test_rejects_unknown_fields(self):
        q = sample_questions()[0]
        with pytest.raises(ValidationError):
            Question.from_dict(q.to_dict() | {"unexpected": 1})

    def test_difficulty_out_of_range(self):
        q = sample_questions()[0]
        with pytest.raises(ValidationError):
            Question.from_dict(q.to_dict() | {"difficulty": 9})

    def test_json_schema_names_required_fields(self):
        schema = Question.model_json_schema()
        required = {"id", "role", "prompt", "reference_points", "depth_notes"}
        assert required <= set(schema["required"])


class TestSession:
    def make_session(self) -> Session:
        return Session(
            session_id="s_001",
            role="senior_backend",
            question_ids=["q_001", "q_002"],
            started_at=datetime(2026, 9, 22, 10, 0, tzinfo=timezone.utc),
            answers=[
                AnswerMeta(
                    answer_id="a_001",
                    question_id="q_001",
                    start_ts=0.0,
                    end_ts=120.5,
                    audio_path="data/recordings/s_001/a_001.wav",
                    video_path="data/recordings/s_001/a_001.mp4",
                )
            ],
        )

    def test_status_defaults_to_started(self):
        assert self.make_session().status is SessionStatus.STARTED

    def test_roundtrips_through_dict(self):
        session = self.make_session()
        assert Session.from_dict(session.to_dict()) == session

    def test_json_shape(self):
        data = self.make_session().to_dict()
        assert data["status"] == "started"
        assert isinstance(data["created_at"], str)
        answer = data["answers"][0]
        assert answer["answer_id"] == "a_001"
        assert answer["audio_path"].endswith(".wav")
        assert answer["video_path"].endswith(".mp4")

    def test_answer_segment_end_not_before_start(self):
        with pytest.raises(ValidationError):
            AnswerMeta(
                answer_id="a_001",
                question_id="q_001",
                start_ts=10.0,
                end_ts=5.0,
                audio_path="a.wav",
                video_path="a.mp4",
            )

    def test_raw_clips_default_empty(self):
        session = self.make_session()
        assert session.raw_clips == []
        assert session.recording_question_id is None
        assert session.recording_started_ts is None

    def test_roundtrips_raw_and_segment_clips(self):
        session = self.make_session()
        session.raw_clips.append(
            RawClip(
                answer_id="a_002",
                question_id="q_002",
                start_ts=1.5,
                end_ts=40.0,
                video_path="data/tmp/s_001/a_002.webm",
            )
        )
        restored = Session.from_dict(session.to_dict())
        assert restored == session
        assert restored.raw_clips == session.raw_clips


class TestRawClip:
    def make_clip(self) -> RawClip:
        return RawClip(
            answer_id="a_001",
            question_id="q_001",
            start_ts=1.5,
            end_ts=40.0,
            video_path="data/tmp/s_001/a_001.webm",
        )

    def test_roundtrips_through_dict(self):
        clip = self.make_clip()
        assert RawClip.from_dict(clip.to_dict()) == clip

    def test_json_shape(self):
        data = self.make_clip().to_dict()
        assert data["question_id"] == "q_001"
        assert data["video_path"].endswith(".webm")

    def test_end_not_before_start_rejected(self):
        with pytest.raises(ValidationError):
            RawClip(
                answer_id="a_001",
                question_id="q_001",
                start_ts=10.0,
                end_ts=5.0,
                video_path="a.webm",
            )


class TestBodyLandmarksModels:
    def make_body_meta(self) -> AnswerMeta:
        return AnswerMeta(
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=10.0,
            audio_path="data/recordings/s_001/a_001.wav",
            video_path="data/recordings/s_001/a_001.mp4",
            landmarks_path="data/recordings/s_001/a_001.landmarks.jsonl",
            body=BodyMetrics(sample_fps=5.0, frame_count=3),
        )

    def test_landmark_roundtrips_through_dict(self):
        lm = Landmark(x=0.1, y=0.2, z=-0.01, visibility=0.95)
        assert Landmark.from_dict(lm.to_dict()) == lm

    def test_frame_roundtrips_through_dict(self):
        frame = FrameLandmarks(
            t_seconds=1.25,
            face=[Landmark(x=0.1, y=0.2, visibility=None)],
            pose=[],
            left_hand=[Landmark(x=0.5, y=0.5, z=0.0)],
        )
        assert FrameLandmarks.from_dict(frame.to_dict()) == frame

    def test_body_metrics_roundtrips_through_dict(self):
        metrics = BodyMetrics(sample_fps=5.0, frame_count=3)
        assert BodyMetrics.from_dict(metrics.to_dict()) == metrics

    def test_answer_meta_holds_body_and_path_and_roundtrips(self):
        meta = self.make_body_meta()
        assert meta.landmarks_path and meta.body is not None
        restored = AnswerMeta.model_validate(meta.model_dump(mode="json"))
        assert restored == meta
        assert restored.body.sample_fps == 5.0 and restored.body.frame_count == 3

    def test_json_shape_omits_raw_landmarks(self):
        data = self.make_body_meta().model_dump(mode="json")
        expected = {"sample_fps", "frame_count", "eye_contact", "posture", "gesture"}
        assert set(data["body"]) == expected


class TestAnswerResult:
    def make_result(self) -> AnswerResult:
        return AnswerResult(
            answer_id="a_001",
            question_id="q_001",
            competencies=CompetencyScores(
                presence=CompetencyScore(
                    score=2, evidence=["eye contact 41% (<60% target)", "3 pauses >4s"]
                ),
                communication=CompetencyScore(score=3, evidence=["WPM 138", "4.1 fillers/min"]),
                technical_depth=CompetencyScore(
                    score=None, flags=["low specific-term ratio"], note="LLM required"
                ),
                structure=CompetencyScore(
                    score=None, flags=["no clear Result"], note="LLM required"
                ),
                ownership=CompetencyScore(
                    score=None, flags=["we/I ratio high"], note="LLM required"
                ),
            ),
            overall=OverallScore(
                delivery_score=2.6, full_score=None, recommendation="delivery-only"
            ),
        )

    def test_output_contract_shape(self):
        data = self.make_result().to_dict()
        assert set(data["competencies"]) == CONTRACT_COMPETENCIES
        assert data["competencies"]["presence"] == {
            "score": 2,
            "evidence": ["eye contact 41% (<60% target)", "3 pauses >4s"],
            "flags": [],
            "note": None,
            "status": "scored",
        }
        assert data["competencies"]["technical_depth"] == {
            "score": None,
            "evidence": [],
            "flags": ["low specific-term ratio"],
            "note": "LLM required",
            "status": "pending",
        }
        assert data["overall"] == {
            "delivery_score": 2.6,
            "full_score": None,
            "full_coverage": None,
            "recommendation": "delivery-only",
        }

    def test_roundtrips_through_dict(self):
        result = self.make_result()
        assert AnswerResult.from_dict(result.to_dict()) == result

    def test_content_competency_defaults_to_unscored(self):
        cs = CompetencyScore()
        assert cs.score is None
        assert cs.evidence == []
        assert cs.flags == []
        assert cs.note is None
        assert cs.status is CompetencyStatus.PENDING

    def test_score_out_of_range_rejected(self):
        with pytest.raises(ValidationError):
            CompetencyScore(score=5)

    def test_output_contract_records_a_not_applicable_status(self):
        """Pending and not-applicable are the same score=None; the JSON must say which."""
        result = AnswerResult(
            answer_id="a_001",
            question_id="q_002",
            competencies=CompetencyScores(
                technical_depth=CompetencyScore(
                    status=CompetencyStatus.NOT_APPLICABLE,
                    note="no reference points to cover",
                )
            ),
            overall=OverallScore(),
        )

        depth = result.to_dict()["competencies"]["technical_depth"]

        assert depth["score"] is None
        assert depth["status"] == "not_applicable"


class TestCheckerModels:
    """Epic 7 / Story 42: the calibration record — its shape and its round-trip."""

    @staticmethod
    def make_check() -> CompetencyCheck:
        return CompetencyCheck(
            competency="structure",
            label="Structure / Problem-Solving",
            authoritative_score=2,
            checker_score=4,
            diff=2,
            agree=False,
            checker_evidence=["canned: names a decision they drove"],
            note="Structure / Problem-Solving: LLM reads 4 vs pipeline 2 (Δ+2)",
        )

    def test_a_disagreeing_check_serializes_both_verdicts_and_the_diff(self):
        assert self.make_check().to_dict() == {
            "competency": "structure",
            "label": "Structure / Problem-Solving",
            "authoritative_score": 2,
            "checker_score": 4,
            "diff": 2,
            "agree": False,
            "checker_evidence": ["canned: names a decision they drove"],
            "note": "Structure / Problem-Solving: LLM reads 4 vs pipeline 2 (Δ+2)",
        }

    def test_an_agreeing_check_serializes_agree_true_and_no_note(self):
        check = CompetencyCheck(
            competency="ownership",
            label="Ownership / Seniority",
            authoritative_score=3,
            checker_score=3,
            diff=0,
            agree=True,
        )

        data = check.to_dict()
        assert data["agree"] is True
        assert data["note"] is None

    def test_check_and_report_roundtrip_through_dict(self):
        check = self.make_check()
        report = CheckerReport(checks=[check])

        assert CompetencyCheck.from_dict(check.to_dict()) == check
        assert CheckerReport.from_dict(report.to_dict()) == report

    def test_answer_result_carries_the_report_beside_the_scores(self):
        result = TestAnswerResult().make_result().model_copy(
            update={"checker": CheckerReport(checks=[self.make_check()])}
        )

        restored = AnswerResult.from_dict(result.to_dict())

        assert restored.checker is not None
        assert restored.checker.checks[0].authoritative_score == 2
        assert restored.competencies.communication.score == 3


class TestCompetencyStatus:
    """Story 41b: finality is typed, inferred from the score, and never faked."""

    def test_a_score_infers_scored(self):
        assert CompetencyScore(score=3).status is CompetencyStatus.SCORED

    def test_no_score_defaults_to_pending(self):
        assert CompetencyScore(note="LLM required").status is CompetencyStatus.PENDING

    def test_not_applicable_is_preserved_with_a_null_score(self):
        cs = CompetencyScore(
            status=CompetencyStatus.NOT_APPLICABLE, note="no reference points"
        )

        assert cs.score is None
        assert cs.status is CompetencyStatus.NOT_APPLICABLE

    def test_explicit_scored_is_kept(self):
        assert CompetencyScore(score=1, status=CompetencyStatus.SCORED).status is (
            CompetencyStatus.SCORED
        )

    def test_a_score_contradicting_not_applicable_is_rejected(self):
        """The point of the enum: score + not-applicable would silently drop a
        real score out of the full rollup, so it must fail loudly instead."""
        with pytest.raises(ValidationError, match="must be scored, not not_applicable"):
            CompetencyScore(score=3, status=CompetencyStatus.NOT_APPLICABLE)

    def test_a_score_contradicting_explicit_pending_is_rejected(self):
        with pytest.raises(ValidationError, match="must be scored, not pending"):
            CompetencyScore(score=3, status=CompetencyStatus.PENDING)

    def test_status_round_trips_through_dict(self):
        cs = CompetencyScore(status=CompetencyStatus.NOT_APPLICABLE, note="n/a")

        assert CompetencyScore.model_validate(cs.model_dump(mode="json")) == cs

    def test_dict_without_status_still_loads(self):
        """Persisted sessions from before Story 41b have no status key."""
        loaded = CompetencyScore.model_validate(
            {"score": 2, "evidence": ["WPM 138"], "flags": [], "note": None}
        )

        assert loaded.score == 2
        assert loaded.status is CompetencyStatus.SCORED

    def test_dict_without_status_infers_pending(self):
        loaded = CompetencyScore.model_validate({"score": None, "note": "LLM required"})

        assert loaded.status is CompetencyStatus.PENDING


class TestFullCoverageField:
    """Story 41b: coverage is part of the contract, and bounded."""

    def test_overall_score_rejects_out_of_range_full_score(self):
        with pytest.raises(ValidationError):
            OverallScore(full_score=4.5)

    def test_coverage_above_one_is_rejected(self):
        """Coverage is a fraction of rubric weight; >1.0 would mean a double count."""
        with pytest.raises(ValidationError):
            OverallScore(full_score=3.0, full_coverage=1.4)

    def test_coverage_round_trips_in_the_contract(self):
        overall = OverallScore(full_score=3.1, full_coverage=BEHAVIORAL_COVERAGE)

        assert OverallScore.from_dict(overall.to_dict()) == overall


class TestNarrativeField:
    """Story 41c: the persona's prose, and its honest absence."""

    def test_it_defaults_to_none(self):
        assert AnswerResult(
            answer_id="a_001", question_id="q_001", overall=OverallScore()
        ).narrative is None

    def test_it_is_not_confused_with_an_empty_narrative(self):
        """``None`` means the review degraded; ``""`` would mean it ran and said
        nothing, which is a different (and unfixable) failure."""
        result = AnswerResult(
            answer_id="a_001", question_id="q_001", overall=OverallScore()
        )

        assert result.model_copy(update={"narrative": ""}).narrative == ""
        assert result.model_copy(update={"narrative": "  "}).narrative == "  "

    def test_it_round_trips_through_dict(self):
        result = AnswerResult(
            answer_id="a_001",
            question_id="q_001",
            overall=OverallScore(full_score=3.1),
            narrative="Clear on trade-offs; the rollout plan never lands.",
        )

        assert AnswerResult.from_dict(result.to_dict()) == result

    def test_a_session_written_before_the_persona_still_loads(self):
        """No ``narrative`` key at all — the field has to default, or every
        persisted pre-41c session becomes unreadable."""
        loaded = AnswerResult.model_validate(
            {
                "answer_id": "a_001",
                "question_id": "q_001",
                "competencies": {},
                "overall": {"delivery_score": 2.6},
            }
        )

        assert loaded.narrative is None
        assert loaded.overall.delivery_score == 2.6
