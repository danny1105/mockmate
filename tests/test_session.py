"""Epic 2 / Story 7: start-interview flow tests.

The factory is pure: seed a bank in ``tmp_path`` and assert on the returned
:class:`Session`. Real-bank assertions run against the committed sample.
"""

import json
from pathlib import Path

import pytest

from mockmate.interview.questions import QuestionBank
from mockmate.interview.session import start_session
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
