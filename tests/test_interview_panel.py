"""Epic 2 / Story 8: question-presentation UI flow tests.

Handlers take an explicit ``InterviewUIState``, so the whole
start → advance → tick sequence is unit-tested without launching Gradio;
one build test covers the panel's event wiring inside a Blocks context.
"""

import json
from pathlib import Path

import gradio as gr
import pytest

from mockmate.interview.questions import QuestionBank
from mockmate.models import SessionStatus
from mockmate.ui.interview_panel import (
    EMPTY_COUNTDOWN,
    EMPTY_PROGRESS,
    EMPTY_PROMPT,
    QUESTION_SECONDS,
    InterviewUIState,
    advance_question,
    format_time,
    render,
    start_interview,
    tick,
)
from mockmate.ui.tabs import interview_tab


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


@pytest.fixture
def state() -> InterviewUIState:
    return InterviewUIState()


class TestFormatTime:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(0, "00:00"), (59, "00:59"), (60, "01:00"), (75, "01:15"), (120, "02:00"), (-3, "00:00")],
    )
    def test_mm_ss(self, seconds, expected):
        assert format_time(seconds) == expected


class TestRender:
    def test_pre_start_empty_state(self, state, bank):
        view = render(state, bank)
        assert view.prompt == EMPTY_PROMPT
        assert view.progress == EMPTY_PROGRESS
        assert view.countdown == EMPTY_COUNTDOWN
        assert view.can_advance is False
        assert view.timer_running is False

    def test_first_question_after_start(self, state, bank):
        start_interview(state, "senior_backend", bank)
        view = render(state, bank)
        assert "Prompt 1" in view.prompt
        assert view.progress == "**Question 1 of 3**"
        assert view.countdown == "**Time left:** 02:00"
        assert view.can_advance is True
        assert view.timer_running is True


class TestStartInterview:
    def test_creates_live_session_seeded_from_bank(self, state, bank):
        start_interview(state, "senior_backend", bank)
        assert state.session is not None
        assert state.session.role == "senior_backend"
        assert state.session.question_ids == ["q_001", "q_002", "q_003"]
        assert state.session.status is SessionStatus.STARTED  # transitions = Story 9

    def test_resets_index_and_countdown(self, state, bank):
        start_interview(state, "senior_backend", bank)
        advance_question(state)
        tick(state)
        start_interview(state, "senior_backend", bank)
        assert state.index == 0
        assert state.seconds_left == QUESTION_SECONDS

    def test_unknown_role_raises(self, state, bank):
        with pytest.raises(ValueError, match="no questions for role"):
            start_interview(state, "ml", bank)


class TestAdvanceQuestion:
    def test_moves_to_next_and_resets_countdown(self, state, bank):
        start_interview(state, "senior_backend", bank)
        tick(state)
        tick(state)
        advance_question(state)
        assert state.index == 1
        assert state.seconds_left == QUESTION_SECONDS

    def test_clamps_on_last_question(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for _ in range(5):
            advance_question(state)
        assert state.index == 2

    def test_noop_without_session(self, state):
        advance_question(state)
        assert state.session is None
        assert state.index == 0

    def test_view_disables_advance_on_last_question(self, state, bank):
        start_interview(state, "senior_backend", bank)
        while state.index < 2:
            advance_question(state)
        view = render(state, bank)
        assert view.can_advance is False
        assert view.progress == "**Question 3 of 3**"


class TestTick:
    def test_decrements_once(self, state, bank):
        start_interview(state, "senior_backend", bank)
        tick(state)
        assert state.seconds_left == QUESTION_SECONDS - 1

    def test_floors_at_zero_without_auto_advance(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for _ in range(QUESTION_SECONDS + 10):
            tick(state)
        assert state.seconds_left == 0
        assert state.index == 0
        assert render(state, bank).timer_running is False

    def test_noop_without_session(self, state):
        tick(state)
        assert state.seconds_left == QUESTION_SECONDS


class TestPanelBuild:
    def test_interview_tab_builds_with_controls(self):
        with gr.Blocks():
            tab = interview_tab()
        assert isinstance(tab, gr.Tab)
