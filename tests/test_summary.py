"""Epic 2 / Story 10: post-session summary tests.

``summarize`` is pure — sessions are built directly with the fields the
state machine would have stamped, no question bank needed.
"""

from datetime import datetime

import pytest

from mockmate.interview.summary import SessionSummary, format_duration, summarize
from mockmate.models import Session, SessionStatus


def completed_session(**overrides) -> Session:
    base = dict(
        session_id="s_test",
        role="senior_backend",
        question_ids=["q_001", "q_002", "q_003"],
        status=SessionStatus.COMPLETED,
        started_at=datetime(2026, 1, 1, 10, 0, 0),
        completed_at=datetime(2026, 1, 1, 10, 12, 34),
    )
    base.update(overrides)
    return Session(**base)


class TestSummarize:
    def test_rolls_up_role_count_and_duration(self):
        summary = summarize(completed_session())
        assert isinstance(summary, SessionSummary)
        assert summary.role == "senior_backend"
        assert summary.questions_answered == 3
        assert summary.duration_seconds == 754.0

    def test_questions_answered_is_len_question_ids(self):
        summary = summarize(completed_session(question_ids=["q_001"]))
        assert summary.questions_answered == 1

    @pytest.mark.parametrize("status", [SessionStatus.STARTED, SessionStatus.IN_PROGRESS])
    def test_rejects_non_completed_session(self, status):
        with pytest.raises(ValueError, match="expected 'completed'"):
            summarize(completed_session(status=status, started_at=None, completed_at=None))

    def test_missing_timestamps_yield_none_duration(self):
        summary = summarize(completed_session(started_at=None, completed_at=None))
        assert summary.duration_seconds is None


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
