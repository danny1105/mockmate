"""Epic 2 / Story 10 + Epic 3 / Story 14b: Results tab rendering tests.

``results_markdown`` and the playback views are pure, so empty vs. in-progress
vs. completed, converted vs. fallback, and index handling are all tested
without a Blocks context; one build test covers the panel component wiring.
"""Epic 2 / Story 10 + Epic 3 / Story 14a: Results tab rendering tests.

``results_markdown`` is pure, so empty vs. in-progress vs. completed and the
per-answer duration listing are tested without a Blocks context; one build
test covers the panel component.
"""

from datetime import datetime

import gradio as gr
import pytest

from mockmate.interview.questions import QuestionBank
from mockmate.models import AnswerMeta, Question, Session, SessionStatus
from mockmate.ui.results_panel import (
    EMPTY_RESULTS,
    PLAYBACK_PROMPT,
    SegmentPlaybackView,
    answer_choices,
    playback_view,
    results_markdown,
    results_panel,
)


def question(question_id: str, prompt: str) -> Question:
    return Question(
        id=question_id,
        role="senior_backend",
        topic="system_design",
        difficulty=3,
        prompt=prompt,
        reference_points=[],
        depth_notes="d",
    )


def bank() -> QuestionBank:
    return QuestionBank(questions=(question("q_001", "Design a rate limiter."),))


from mockmate.interview.summary import summarize
from mockmate.models import AnswerMeta, Session, SessionStatus
from mockmate.ui.results_panel import (
    EMPTY_RESULTS,
    results_markdown,
    results_panel,
    summary_markdown,
)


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


def session(status: SessionStatus, **overrides) -> Session:
    base = dict(
        session_id="s_test",
        role="senior_backend",
        question_ids=["q_001", "q_002", "q_003"],
        status=status,
        started_at=datetime(2026, 1, 1, 10, 0, 0),
        completed_at=datetime(2026, 1, 1, 10, 12, 34),
        answers=answers(("q_001", 0.0, 75.0), ("q_002", 80.0, 240.0)),
    )
    base.update(overrides)
    return Session(**base)


def completed_with_answers() -> Session:
    return session(
        SessionStatus.COMPLETED,
        answers=answers(("q_001", 0.0, 75.0), ("q_002", 80.0, 240.0)),
    )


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
        assert "**Questions answered:** 2" in md
        assert "**Total duration:** 12:34" in md

    def test_completed_session_without_timestamps_shows_placeholder_duration(self):
        md = results_markdown(session(SessionStatus.COMPLETED, started_at=None, completed_at=None))
        assert "**Total duration:** —" in md

    def test_completed_session_lists_answers_with_durations(self):
        md = summary_markdown(summarize(session(SessionStatus.COMPLETED)))
        assert "**Recorded answers:**" in md
        assert "1. q_001 — 1:15" in md
        assert "2. q_002 — 2:40" in md


class TestAnswerChoices:
    def test_no_session_yields_no_choices(self):
        assert answer_choices(None, bank()) == ([], None)

    def test_in_progress_session_yields_no_choices(self):
        assert answer_choices(session(SessionStatus.IN_PROGRESS), bank()) == ([], None)

    def test_labels_answers_with_prompt_and_duration(self):
        choices, value = answer_choices(completed_with_answers(), bank())
        assert [label for label, _ in choices] == [
            "1. Design a rate limiter. — 1:15",
            "2. q_002 — 2:40",
        ]
        assert [v for _, v in choices] == [0, 1]
        assert value == 0

    def test_unknown_question_falls_back_to_id(self):
        choices, _ = answer_choices(completed_with_answers(), bank())
        assert "2. q_002 — 2:40" in choices[1][0]

    def test_no_answers_yields_no_choices(self):
        choices, value = answer_choices(session(SessionStatus.COMPLETED), bank())
        assert choices == [] and value is None


class TestPlaybackView:
    def test_converted_segment_feeds_both_players(self):
        view = playback_view(completed_with_answers(), 0, bank())
        assert view == SegmentPlaybackView(
            visible=True,
            audio_path="/media/a_001.wav",
            video_path="/media/a_001.mp4",
            note=PLAYBACK_PROMPT,
        )

    def test_unconverted_segment_hides_audio_and_notes_format(self):
        unconverted = AnswerMeta(
            answer_id="a_010",
            question_id="q_001",
            start_ts=0.0,
            end_ts=30.0,
            audio_path="/media/a_010.webm",
            video_path="/media/a_010.webm",
            converted=False,
            format_note="ffmpeg not found",
        )
        view = playback_view(
            session(SessionStatus.COMPLETED, answers=[unconverted]),
            0,
            bank(),
        )
        assert view.visible is True
        assert view.audio_path is None
        assert view.video_path == "/media/a_010.webm"
        assert "ffmpeg not found" in view.note
        assert PLAYBACK_PROMPT in view.note

    def test_out_of_range_index_is_hidden(self):
        view = playback_view(completed_with_answers(), 9, bank())
        assert view == SegmentPlaybackView(False, None, None, "")

    def test_none_index_is_hidden(self):
        view = playback_view(completed_with_answers(), None, bank())
        assert not view.visible

    @pytest.mark.parametrize(
        "value",
        [None, session(SessionStatus.IN_PROGRESS), session(SessionStatus.STARTED)],
    )
    def test_unreadable_session_is_hidden(self, value):
        assert not playback_view(value, 0, bank()).visible


class TestResultsPanelBuild:
    def test_panel_builds_with_empty_state(self):
        with gr.Blocks():
            panel = results_panel()
        assert isinstance(panel.body, gr.Markdown)
        assert isinstance(panel.selector, gr.Dropdown)
        assert isinstance(panel.note, gr.Markdown)
        assert isinstance(panel.audio, gr.Audio)
        assert isinstance(panel.video, gr.Video)
        assert panel.body.value == EMPTY_RESULTS
        assert len(panel.outputs) == 5
        assert len(panel.playback_outputs) == 3
