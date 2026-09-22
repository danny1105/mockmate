"""Epic 2 / Story 10: Results tab rendering tests.

``results_markdown`` is pure, so empty vs. in-progress vs. completed is
tested without a Blocks context; one build test covers the panel component.
"""

from datetime import datetime

import gradio as gr

from mockmate.models import Session, SessionStatus
from mockmate.ui.results_panel import EMPTY_RESULTS, results_markdown, results_panel


def session(status: SessionStatus, **overrides) -> Session:
    base = dict(
        session_id="s_test",
        role="senior_backend",
        question_ids=["q_001", "q_002", "q_003"],
        status=status,
        started_at=datetime(2026, 1, 1, 10, 0, 0),
        completed_at=datetime(2026, 1, 1, 10, 12, 34),
    )
    base.update(overrides)
    return Session(**base)


class TestResultsMarkdown:
    def test_no_session_shows_empty_state(self):
        assert results_markdown(None) == EMPTY_RESULTS

    def test_in_progress_session_shows_empty_state(self):
        assert results_markdown(session(SessionStatus.IN_PROGRESS)) == EMPTY_RESULTS

    def test_started_session_shows_empty_state(self):
        assert (
            results_markdown(session(SessionStatus.STARTED, started_at=None, completed_at=None))
            == EMPTY_RESULTS
        )

    def test_completed_session_shows_summary(self):
        md = results_markdown(session(SessionStatus.COMPLETED))
        assert md != EMPTY_RESULTS
        assert "Session summary" in md
        assert "**Role:** senior_backend" in md
        assert "**Questions answered:** 3" in md
        assert "**Total duration:** 12:34" in md

    def test_completed_session_without_timestamps_shows_placeholder_duration(self):
        md = results_markdown(session(SessionStatus.COMPLETED, started_at=None, completed_at=None))
        assert "**Total duration:** —" in md


class TestResultsPanelBuild:
    def test_panel_builds_with_empty_state(self):
        with gr.Blocks():
            body = results_panel()
        assert isinstance(body, gr.Markdown)
