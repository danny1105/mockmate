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
    CompetencyScore,
    CompetencyScores,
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
        }
        assert data["competencies"]["technical_depth"] == {
            "score": None,
            "evidence": [],
            "flags": ["low specific-term ratio"],
            "note": "LLM required",
        }
        assert data["overall"] == {
            "delivery_score": 2.6,
            "full_score": None,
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

    def test_score_out_of_range_rejected(self):
        with pytest.raises(ValidationError):
            CompetencyScore(score=5)
