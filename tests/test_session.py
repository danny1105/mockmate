"""Epic 2 / Story 7 + Story 9: start-interview flow and state-machine tests.

The factory is pure: seed a bank in ``tmp_path`` and assert on the returned
:class:`Session`. ``begin_answer`` / ``advance_answer`` / ``complete_session``
drive the validated ``STARTED → IN_PROGRESS → COMPLETED`` lifecycle.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from mockmate.interview.questions import QuestionBank
from mockmate.interview.session import (
    InvalidTransitionError,
    advance_answer,
    begin_answer,
    complete_session,
    start_session,
)
from mockmate.models import Session, SessionStatus
from mockmate.storage import session_dir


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
def bank(tmp_path: Path) -> QuestionBank:
    return make_bank("senior_backend", tmp_path)


class TestStartSession:
    def test_builds_session_for_role(self, bank):
        session = start_session("senior_backend", bank)
        assert isinstance(session, Session)
        assert session.role == "senior_backend"
        assert session.status is SessionStatus.STARTED

    def test_seeds_question_ids_in_bank_order(self, bank):
        session = start_session("senior_backend", bank)
        assert session.question_ids == ["q_001", "q_002", "q_003"]

    def test_started_at_is_none_until_state_machine(self, bank):
        assert start_session("senior_backend", bank).started_at is None

    def test_distinct_ids_across_calls(self, bank):
        assert (
            start_session("senior_backend", bank).session_id
            != start_session("senior_backend", bank).session_id
        )

    def test_injected_session_id_respected(self, bank):
        assert start_session("senior_backend", bank, session_id="s_001").session_id == "s_001"

    def test_session_id_is_safe_storage_component(self, bank, tmp_path: Path):
        session = start_session("senior_backend", bank)
        assert session_dir(session.session_id, root=tmp_path) == tmp_path / session.session_id

    def test_unknown_role_raises(self, bank):
        with pytest.raises(ValueError, match="no questions for role 'ml'"):
            start_session("ml", bank)

    def test_roundtrips_through_dict(self, bank):
        session = start_session("senior_backend", bank)
        assert Session.from_dict(session.to_dict()) == session

    def test_loads_committed_sample_bank(self):
        bank = QuestionBank.load_from_dir(Path("data/questions"))
        session = start_session("senior_backend", bank)
        assert session.question_ids == ["q_001", "q_002"]


@pytest.fixture
def session(bank: QuestionBank) -> Session:
    return start_session("senior_backend", bank)


class TestBeginAnswer:
    def test_first_answer_moves_to_in_progress(self, session):
        begin_answer(session)
        assert session.status is SessionStatus.IN_PROGRESS

    def test_stamps_started_at_and_first_boundary(self, session):
        begin_answer(session)
        assert session.started_at is not None
        assert session.current_question_id == "q_001"

    def test_injectable_started_at(self, session):
        fixed = datetime(2026, 1, 2, 3, 4, 5)
        begin_answer(session, now=fixed)
        assert session.started_at == fixed

    def test_rejects_when_already_in_progress(self, session):
        begin_answer(session)
        with pytest.raises(InvalidTransitionError, match="already in_progress"):
            begin_answer(session)

    def test_rejects_when_completed(self, session):
        begin_answer(session)
        complete_session(session)
        with pytest.raises(InvalidTransitionError, match="completed → in_progress"):
            begin_answer(session)


class TestAdvanceAnswer:
    def _begun(self, session: Session) -> Session:
        begin_answer(session)
        return session

    def test_moves_boundary_to_next_question(self, session):
        session = self._begun(session)
        advance_answer(session)
        assert session.status is SessionStatus.IN_PROGRESS
        assert session.current_question_id == "q_002"
        assert session.started_at is not None
        assert session.completed_at is None

    def test_advance_past_last_completes(self, session):
        session = self._begun(session)
        advance_answer(session)
        advance_answer(session)
        advance_answer(session)
        assert session.status is SessionStatus.COMPLETED
        assert session.completed_at is not None
        assert session.current_question_id is None

    def test_advancing_clears_boundary_only_at_completion(self, session):
        session = self._begun(session)
        advance_answer(session)
        advance_answer(session)
        assert session.status is SessionStatus.IN_PROGRESS
        assert session.current_question_id == "q_003"
        advance_answer(session)
        assert session.completed_at is not None
        assert session.current_question_id is None

    def test_single_question_session_completes_on_first_advance(self, tmp_path: Path):
        bank = make_bank("senior_backend", tmp_path, n=1)
        session = start_session("senior_backend", bank)
        begin_answer(session)
        advance_answer(session)
        assert session.status is SessionStatus.COMPLETED
        assert session.current_question_id is None

    def test_rejects_from_started(self, session):
        with pytest.raises(InvalidTransitionError, match="expected 'in_progress'"):
            advance_answer(session)

    def test_rejects_once_completed(self, session):
        session = self._begun(session)
        advance_answer(session)
        advance_answer(session)
        advance_answer(session)
        with pytest.raises(InvalidTransitionError, match="expected 'in_progress'"):
            advance_answer(session)

    def test_rejects_unknown_current_question(self, session):
        session = self._begun(session)
        session.current_question_id = "q_999"
        with pytest.raises(ValueError, match="not in this session's question_ids"):
            advance_answer(session)


class TestCompleteSession:
    def test_begun_then_completed(self, session):
        begin_answer(session)
        complete_session(session)
        assert session.status is SessionStatus.COMPLETED
        assert session.completed_at is not None
        assert session.completed_at >= session.started_at
        assert session.current_question_id is None

    def test_injectable_completed_at(self, session):
        begin_answer(session)
        fixed = datetime(2026, 1, 2, 3, 4, 5)
        complete_session(session, now=fixed)
        assert session.completed_at == fixed

    def test_rejects_skipping_started(self, session):
        with pytest.raises(InvalidTransitionError, match="started → completed"):
            complete_session(session)

    def test_rejects_double_completion(self, session):
        begin_answer(session)
        complete_session(session)
        with pytest.raises(InvalidTransitionError, match="already completed"):
            complete_session(session)


class TestFullLifecycle:
    def test_started_then_completed_at_monotonic(self, session):
        begin = datetime(2026, 1, 2, 3, 4, 5)
        begin_answer(session, now=begin)
        advance_answer(session, now=begin + timedelta(minutes=2))
        advance_answer(session, now=begin + timedelta(minutes=5))
        advance_answer(session, now=begin + timedelta(minutes=8))
        assert session.status is SessionStatus.COMPLETED
        assert session.started_at == begin
        assert session.completed_at == begin + timedelta(minutes=8)
        assert session.completed_at > session.started_at
