"""Epic 3 / Story 12: per-answer recording lifecycle tests.

The recorder is pure state-machine wiring keyed off the session boundary:
``begin_recording`` opens a clip anchored to ``current_question_id``,
``end_recording`` closes it into ``session.raw_clips`` (upsert-on-retake),
and ``current_question_clip`` drives the Next gate. All clock dependence is
injected, so the lifecycle is tested without a browser, Gradio, or hardware —
and nothing touches disk (segmentation + persistence are Story 13).
"""

import json
from pathlib import Path

import pytest

from mockmate.capture.recorder import (
    RecordingError,
    begin_recording,
    current_question_clip,
    end_recording,
)
from mockmate.interview.questions import QuestionBank
from mockmate.interview.session import advance_answer, begin_answer, start_session
from mockmate.models import Session, SessionStatus


def question(i: int, role: str) -> dict:
    return {
        "id": f"q_{i:03d}",
        "role": role,
        "topic": "system_design",
        "difficulty": 3,
        "prompt": f"Prompt {i}",
        "reference_points": [],
        "depth_notes": "d",
    }


def make_bank(role: str, tmp_path: Path, n: int = 3) -> QuestionBank:
    (tmp_path / "bank.json").write_text(json.dumps([question(i, role) for i in range(1, n + 1)]))
    return QuestionBank.load_from_dir(tmp_path)


@pytest.fixture
def session(tmp_path: Path) -> Session:
    bank = make_bank("senior_backend", tmp_path)
    return start_session("senior_backend", bank)


class Clock:
    """Deterministic wall-clock substitute: returns ``t`` then steps forward."""

    def __init__(self, start: float = 0.0, step: float = 5.0) -> None:
        self.t = start
        self.step = step

    def __call__(self) -> float:
        value = self.t
        self.t += self.step
        return value


@pytest.fixture
def clock() -> Clock:
    return Clock()


class TestBeginRecording:
    def test_anchors_to_current_boundary(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        assert session.recording_question_id == "q_001"
        assert session.recording_started_ts == 0.0

    def test_tracks_boundary_forward(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        end_recording(session, "a.webm", clock=clock)
        advance_answer(session)
        begin_recording(session, clock=clock)
        assert session.recording_question_id == "q_002"

    def test_rejects_before_session_in_progress(self, session, clock):
        with pytest.raises(RecordingError, match="expected 'in_progress'"):
            begin_recording(session, clock=clock)

    def test_rejects_without_boundary(self, session, clock):
        begin_answer(session)
        session.current_question_id = None
        with pytest.raises(RecordingError, match="no current answer boundary"):
            begin_recording(session, clock=clock)

    def test_rejects_second_start(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        with pytest.raises(RecordingError, match="recording already active"):
            begin_recording(session, clock=clock)


class TestEndRecording:
    def test_appends_clip_for_recorded_question(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        clip = end_recording(session, "a_001.webm", clock=clock)
        assert clip.question_id == "q_001"
        assert clip.start_ts == 0.0
        assert clip.end_ts == 5.0
        assert clip.video_path == "a_001.webm"
        assert session.raw_clips == [clip]

    def test_clears_active_recording(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        end_recording(session, "a.webm", clock=clock)
        assert session.recording_question_id is None
        assert session.recording_started_ts is None

    def test_does_not_advance_or_persist(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        end_recording(session, "a.webm", clock=clock)
        assert session.current_question_id == "q_001"
        assert session.answers == []  # Story 13 builds AnswerMeta segments

    def test_rejects_without_active_recording(self, session, clock):
        begin_answer(session)
        with pytest.raises(RecordingError, match="no active recording"):
            end_recording(session, "a.webm", clock=clock)

    def test_rejects_empty_path(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        with pytest.raises(RecordingError, match="no clip path captured"):
            end_recording(session, "", clock=clock)


class TestUpsertOnRetake:
    def test_reretake_replaces_prior_clip_for_question(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        first = end_recording(session, "take1.webm", clock=clock)
        begin_recording(session, clock=clock)
        second = end_recording(session, "take2.webm", clock=clock)
        assert session.raw_clips == [second]
        assert first.video_path == "take1.webm"
        assert second.video_path == "take2.webm"

    def test_distinct_questions_append(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        end_recording(session, "a.webm", clock=clock)
        advance_answer(session)
        begin_recording(session, clock=clock)
        end_recording(session, "b.webm", clock=clock)
        assert [clip.question_id for clip in session.raw_clips] == ["q_001", "q_002"]


class TestCurrentQuestionClip:
    def test_none_without_a_boundary(self, session, clock):
        assert current_question_clip(session) is None

    def test_none_until_recorded(self, session, clock):
        begin_answer(session)
        assert current_question_clip(session) is None

    def test_returns_clip_after_stop(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        clip = end_recording(session, "a.webm", clock=clock)
        assert current_question_clip(session) is clip

    def test_moves_with_the_boundary(self, session, clock):
        begin_answer(session)
        begin_recording(session, clock=clock)
        end_recording(session, "a.webm", clock=clock)
        advance_answer(session)
        assert current_question_clip(session) is None
        begin_recording(session, clock=clock)
        end_recording(session, "b.webm", clock=clock)
        assert current_question_clip(session).question_id == "q_002"


class TestFullSequence:
    def test_three_answers_hold_one_clip_each(self, session, clock):
        begin_answer(session)
        for expected in ("q_001", "q_002", "q_003"):
            begin_recording(session, clock=clock)
            clip = end_recording(session, f"{expected}.webm", clock=clock)
            assert clip.question_id == expected
            advance_answer(session)
        assert session.status is SessionStatus.COMPLETED
        assert [clip.question_id for clip in session.raw_clips] == ["q_001", "q_002", "q_003"]
