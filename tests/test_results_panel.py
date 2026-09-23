"""Epic 2 / Story 10 + Epic 3 / Story 14b: Results tab rendering tests.

``results_markdown`` and the playback views are pure, so empty vs. in-progress
vs. completed, converted vs. fallback, and index handling are all tested
without a Blocks context; one build test covers the panel component wiring.
"""

from datetime import datetime

import gradio as gr
import pytest

from mockmate.interview.questions import QuestionBank
from mockmate.interview.summary import summarize
from mockmate.models import (
    AnswerMeta,
    AnswerResult,
    CompetencyScore,
    CompetencyScores,
    OverallScore,
    Question,
    Session,
    SessionStatus,
)
from mockmate.ui.results_panel import (
    EMPTY_RESULTS,
    PLAYBACK_PROMPT,
    SegmentPlaybackView,
    _metrics_line,
    analysis_markdown,
    analysis_pending,
    answer_choices,
    playback_view,
    results_markdown,
    results_panel,
    summary_markdown,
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
        choices, value = answer_choices(session(SessionStatus.COMPLETED, answers=[]), bank())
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


class TestAnalysisRendering:
    """Story 21: the honest delivery-only picture for a completed session."""

    def analyzed_meta(self) -> AnswerMeta:
        return AnswerMeta(
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=75.0,
            audio_path="/media/a_001.wav",
            video_path="/media/a_001.mp4",
            transcript=None,
        )

    def analyzed_session(self, **overrides) -> Session:
        from mockmate.models import FillerMetrics, PaceMetrics, TranscriptionResult, VoiceMetrics

        meta = AnswerMeta(
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=75.0,
            audio_path="/media/a_001.wav",
            video_path="/media/a_001.mp4",
            transcript=TranscriptionResult(text="Design a rate limiter using a token bucket."),
            voice=VoiceMetrics(
                pace=PaceMetrics(wpm=138.0, word_count=8, speaking_seconds=3.5),
                fillers=FillerMetrics(count=2, rate_per_minute=4.1, speaking_seconds=3.5),
            ),
        )
        result = AnswerResult(
            answer_id="a_001",
            question_id="q_001",
            competencies=CompetencyScores(
                presence=CompetencyScore(
                    score=3,
                    evidence=["energy steady across halves (half2/half1 = 0.95)"],
                    note="voice-only perspective; body-language signals land in Epic 5",
                ),
                communication=CompetencyScore(score=4, evidence=["WPM 138.0", "4.1 fillers/min"]),
                technical_depth=CompetencyScore(note="LLM required"),
                structure=CompetencyScore(note="LLM required"),
                ownership=CompetencyScore(note="LLM required"),
            ),
            overall=OverallScore(),
        )
        base = dict(
            session_id="s_test",
            role="senior_backend",
            question_ids=["q_001"],
            status=SessionStatus.COMPLETED,
            started_at=datetime(2026, 1, 1, 10, 0, 0),
            completed_at=datetime(2026, 1, 1, 10, 12, 34),
            answers=[meta],
            results=[result],
        )
        base.update(overrides)
        return Session(**base)

    def test_incomplete_analysis_shows_running_notice(self):
        s = session(SessionStatus.COMPLETED, answers=answers(("q_001", 0.0, 75.0)), results=[])
        assert analysis_pending(s) is True
        md = results_markdown(s, bank())
        assert "Delivery analysis" in md
        assert "running in the background" in md

    def test_complete_analysis_shows_scores_and_evidence(self):
        md = results_markdown(self.analyzed_session(), bank())
        assert "**Communication Clarity:** 4 — Strong yes" in md
        assert "**Presence / Confidence:** 3 — Yes" in md
        assert "voice-only perspective" in md
        assert "WPM 138.0" in md
        assert "energy steady across halves" in md

    def test_pending_llm_and_no_fake_overall(self):
        md = results_markdown(self.analyzed_session(), bank())
        assert "Pending LLM (Epic 7):** Technical Depth" in md
        assert "not rolled up yet" in md
        assert "no score is faked" in md

    def test_metrics_and_transcript_shown(self):
        md = results_markdown(self.analyzed_session(), bank())
        assert "**Voice metrics:** 138.0 WPM · 2 fillers (4.1/min)" in md
        assert "<summary>Transcript</summary>" in md
        assert "Design a rate limiter using a token bucket." in md

    def test_pending_analysis_false_when_results_present(self):
        assert analysis_pending(self.analyzed_session()) is False

    def test_pending_analysis_false_without_session(self):
        assert analysis_pending(None) is False

    def test_analysis_markdown_empty_when_not_completed(self):
        assert analysis_markdown(session(SessionStatus.IN_PROGRESS), bank()) == ""

    def test_unconverted_segment_notes_energy_na(self):
        from mockmate.models import AnswerMeta as AM
        from mockmate.models import PaceMetrics, VoiceMetrics

        s = self.analyzed_session()
        s.answers = [
            AM(
                answer_id="a_001",
                question_id="q_001",
                start_ts=0.0,
                end_ts=10.0,
                audio_path="/media/a_001.webm",
                video_path="/media/a_001.webm",
                converted=False,
                format_note="ffmpeg not found",
                voice=VoiceMetrics(pace=PaceMetrics(wpm=120.0, word_count=4, speaking_seconds=2.0)),
            )
        ]
        md = analysis_markdown(s, bank())
        assert "energy n/a (segment not normalized)" in md

    def test_metrics_line_rounds_floats_for_display_only(self):
        from mockmate.models import (
            AnswerMeta as AM,
        )
        from mockmate.models import (
            FillerMetrics,
            PaceMetrics,
            PauseMetrics,
            PitchEnergyMetrics,
            VoiceMetrics,
        )

        raw_meta = AM(
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=10.0,
            audio_path="/media/a_001.wav",
            video_path="/media/a_001.mp4",
            voice=VoiceMetrics(
                pace=PaceMetrics(wpm=137.90000000000001, word_count=8, speaking_seconds=3.5),
                fillers=FillerMetrics(count=2, rate_per_minute=4.14, speaking_seconds=3.5),
                pauses=PauseMetrics(
                    count=1, total_seconds=1.9, longest_seconds=1.9100000000000001
                ),
                pitch_energy=PitchEnergyMetrics(
                    energy_mean_rms=0.014300000000000002,
                    energy_std_rms=0.0,
                    energy_half1_rms=0.02,
                    energy_half2_rms=0.028,
                    energy_half2_over_half1=1.4000000000000001,
                ),
            ),
            transcript=None,
        )
        md = _metrics_line(raw_meta)
        assert "137.9 WPM" in md
        assert "4.1/min" in md
        assert "longest 1.91s" in md
        assert "energy 0.014 RMS" in md
        assert "2nd/1st half 1.40" in md
        assert "1.9100000000000001" not in md
        assert raw_meta.voice.pauses.longest_seconds == 1.9100000000000001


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
        assert len(panel.outputs) == 6
        assert len(panel.playback_outputs) == 3
