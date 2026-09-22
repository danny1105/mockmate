"""Epic 2 / Story 10: post-session summary tests.

``summarize`` is pure — sessions are built directly with the fields the
state machine would have stamped, no question bank needed. Story 14a makes
``questions_answered`` the real recorded-answer count (``len(session.answers)``)
and adds per-segment durations, so fixtures carry :class:`AnswerMeta` entries.
"""

from datetime import datetime

import pytest

from mockmate.interview.summary import (
    SegmentTiming,
    SessionSummary,
    format_duration,
    summarize,
)
from mockmate.models import AnswerMeta, Session, SessionStatus


def answers(*pairs: tuple[str, float, float]) -> list[AnswerMeta]:
    """Build one ``AnswerMeta`` per ``(question_id, start_ts, end_ts)`` triple."""
    return [
        AnswerMeta(
            answer_id=f"a_{i:03d}",
            question_id=question_id,
            start_ts=start,
            end_ts=end,
            audio_path=f"/media/a_{i:03d}.wav",
            video_path=f"/media/a_{i:03d}.mp4",
        )
        for i, (question_id, start, end) in enumerate(pairs, start=1)
    ]


def completed_session(**overrides) -> Session:
    base = dict(
        session_id="s_test",
        role="senior_backend",
        question_ids=["q_001", "q_002", "q_003"],
        status=SessionStatus.COMPLETED,
        started_at=datetime(2026, 1, 1, 10, 0, 0),
        completed_at=datetime(2026, 1, 1, 10, 12, 34),
        answers=answers(("q_001", 0.0, 75.0), ("q_002", 80.0, 240.0)),
    )
    base.update(overrides)
    return Session(**base)


class TestSummarize:
    def test_rolls_up_role_count_and_duration(self):
        summary = summarize(completed_session())
        assert isinstance(summary, SessionSummary)
        assert summary.role == "senior_backend"
        assert summary.questions_answered == 2
        assert summary.duration_seconds == 754.0

    def test_questions_answered_is_len_answers_not_question_ids(self):
        one = completed_session(answers=answers(("q_002", 0.0, 10.0)))
        assert summarize(one).questions_answered == 1

    @pytest.mark.parametrize("status", [SessionStatus.STARTED, SessionStatus.IN_PROGRESS])
    def test_rejects_non_completed_session(self, status):
        with pytest.raises(ValueError, match="expected 'completed'"):
            summarize(completed_session(status=status, started_at=None, completed_at=None))

    def test_missing_timestamps_yield_none_duration(self):
        summary = summarize(completed_session(started_at=None, completed_at=None))
        assert summary.duration_seconds is None

    def test_segments_follow_answer_order_with_durations(self):
        summary = summarize(completed_session())
        assert summary.segments == (
            SegmentTiming(question_id="q_001", duration_seconds=75.0),
            SegmentTiming(question_id="q_002", duration_seconds=160.0),
        )

    def test_no_answers_yields_empty_segments(self):
        summary = summarize(completed_session(answers=[]))
        assert summary.questions_answered == 0
        assert summary.segments == ()


class TestFormatDuration:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0, "0:00"),
            (59, "0:59"),
            (60, "1:00"),
            (75, "1:15"),
            (754, "12:34"),
            (3599, "59:59"),
            (3600, "1:00:00"),
            (3725, "1:02:05"),
            (-5, "0:00"),
        ],
    )
    def test_formats(self, seconds, expected):
        assert format_duration(seconds) == expected
