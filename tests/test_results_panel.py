"""Epic 2 / Story 10 + Epic 3 / Story 14b + Epic 4 / Story 21 + Epic 5 / Story 28
+ Epic 6a / Story 32 + Epic 8 / Story 44a/44b: Results tab rendering tests.

``results_markdown`` and the playback views are pure, so empty vs. in-progress
vs. completed, converted vs. fallback, and index handling are all tested
without a Blocks context; one build test covers the panel component wiring.
Story 28 adds the body-metrics line (eye contact, posture, gesture) next to the
voice metrics and the full voice + body Presence score. Story 32 adds the
per-answer rolled-up delivery line and the session-wide delivery headline.
Story 44 adds the three Epic 7 content competencies — each rendering its own
SCORED / NOT_APPLICABLE / PENDING state — plus the persona narrative and the
real ``full_score`` with its band recommendation. Story 44b adds the session
headline: the session full score and band, and a pending suffix conditional on
whether any answer is still open.
"""

from datetime import datetime

import gradio as gr
import pytest

from mockmate.interview.questions import QuestionBank
from mockmate.interview.summary import summarize
from mockmate.models import (
    AnswerMeta,
    AnswerResult,
    BodyMetrics,
    CompetencyScore,
    CompetencyScores,
    CompetencyStatus,
    EyeContactMetrics,
    GestureMetrics,
    OverallScore,
    PostureMetrics,
    Question,
    Session,
    SessionStatus,
)
from mockmate.ui.results_panel import (
    EMPTY_RESULTS,
    PLAYBACK_PROMPT,
    SegmentPlaybackView,
    _body_metrics_line,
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

    def test_completed_session_without_analysis_has_no_headline(self):
        md = results_markdown(session(SessionStatus.COMPLETED))
        assert "**Delivery:**" not in md
        assert "content scoring pending" not in md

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
            body=BodyMetrics(
                sample_fps=5.0,
                frame_count=100,
                eye_contact=EyeContactMetrics(
                    eye_contact_percent=85.0, looked_frames=42, measurable_frames=54
                ),
                posture=PostureMetrics(
                    spine_angles_deg=[3.2, 4.1, 5.0, 6.2, 4.0],
                    mean_angle_deg=4.5,
                    measurable_frames=5,
                ),
                gesture=GestureMetrics(
                    left_movements=[0.01, 0.02, 0.03],
                    right_movements=[0.01, 0.02],
                    mean_movement=0.02,
                    movement_variance=0.02,
                    measurable_transitions=12,
                ),
            ),
        )
        result = AnswerResult(
            answer_id="a_001",
            question_id="q_001",
            competencies=CompetencyScores(
                presence=CompetencyScore(
                    score=4,
                    evidence=[
                        "energy steady across halves (half2/half1 = 0.95)",
                        "eye contact 85% (>= 60% target)",
                        "upright in 100% of frames (band <=15 deg)",
                    ],
                    note=(
                        "presence from voice (energy, pauses) + measured body signals "
                        "(eye contact, posture, gesture); band 4 needs no bad signals and "
                        "at least one strong measured body signal; unmeasured body signals "
                        "are never penalized"
                    ),
                ),
                communication=CompetencyScore(score=4, evidence=["WPM 138.0", "4.1 fillers/min"]),
                technical_depth=CompetencyScore(note="LLM required"),
                structure=CompetencyScore(note="LLM required"),
                ownership=CompetencyScore(note="LLM required"),
            ),
            overall=OverallScore(delivery_score=4.0),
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
            overall=OverallScore(delivery_score=4.0),
        )
        base.update(overrides)
        return Session(**base)

    def test_incomplete_analysis_shows_running_notice(self):
        s = session(SessionStatus.COMPLETED, answers=answers(("q_001", 0.0, 75.0)), results=[])
        assert analysis_pending(s) is True
        md = results_markdown(s, bank())
        assert "Delivery analysis" in md
        assert "running in the background" in md

    def test_complete_analysis_shows_full_presence_with_combined_evidence(self):
        md = results_markdown(self.analyzed_session(), bank())
        assert "**Communication Clarity:** 4 — Strong yes" in md
        assert "**Presence / Confidence:** 4 — Strong yes" in md
        assert "voice-only" not in md
        assert "energy steady across halves" in md
        assert "eye contact 85% (>= 60% target)" in md
        assert "upright in 100% of frames (band <=15 deg)" in md
        assert "measured body signals (eye contact, posture, gesture)" in md
        assert "**Body metrics:**" in md

    def test_rolled_up_overall_and_pending_content(self):
        md = results_markdown(self.analyzed_session(), bank())
        assert "**Technical Depth:** _LLM required_" in md
        assert "**Overall (delivery):** 4.0/4 (content scoring pending)" in md
        assert "not rolled up yet" not in md
        assert "delivery-only" not in md

    def test_unscored_answer_shows_honest_not_scored_line(self):
        s = self.analyzed_session()
        s.results[0].overall = OverallScore()
        md = results_markdown(s, bank())
        assert "**Overall (delivery):** not scored this answer (content scoring pending)" in md

    def test_session_delivery_headline_in_summary(self):
        md = results_markdown(self.analyzed_session(), bank())
        assert "**Delivery:** 4.0/4 (content scoring pending)" in md

    def test_no_headline_when_session_overall_unset(self):
        s = self.analyzed_session()
        s.overall = None
        md = results_markdown(s, bank())
        assert "**Delivery:**" not in md

    def test_metrics_and_transcript_shown(self):
        md = results_markdown(self.analyzed_session(), bank())
        assert "**Voice metrics:** 138.0 WPM · 2 fillers (4.1/min)" in md
        assert "eye contact 85% (42/54 frames)" in md
        assert "posture 4.5° mean (100% upright, 5 frames)" in md
        assert "gesture variance 0.0200 (12 transitions)" in md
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
        assert "body analysis n/a (segment not normalized)" in md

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


class TestBodyMetricsRendering:
    """Story 28: Epic 5's signals beside the voice metrics — honest, no zeros."""

    def meta_with_body(
        self,
        body: BodyMetrics | None,
        *,
        converted: bool = True,
    ) -> AnswerMeta:
        return AnswerMeta(
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=10.0,
            audio_path="/media/a_001.wav",
            video_path="/media/a_001.mp4",
            converted=converted,
            body=body,
        )

    def test_eye_contact_shows_percent_and_frame_counts(self):
        body = BodyMetrics(
            eye_contact=EyeContactMetrics(
                eye_contact_percent=84.60000000000001, looked_frames=42, measurable_frames=54
            )
        )
        line = _body_metrics_line(self.meta_with_body(body))
        assert "eye contact 85% (42/54 frames)" in line
        assert "84.6" not in line

    def test_posture_shows_mean_and_upright_share(self):
        body = BodyMetrics(
            posture=PostureMetrics(
                spine_angles_deg=[3.2, 4.1, 5.0, 6.2, 4.0],
                mean_angle_deg=4.5,
                measurable_frames=5,
            )
        )
        line = _body_metrics_line(self.meta_with_body(body))
        assert "posture 4.5° mean (100% upright, 5 frames)" in line

    def test_posture_upright_share_uses_rubric_threshold(self):
        body = BodyMetrics(
            posture=PostureMetrics(spine_angles_deg=[10.0, 20.0], mean_angle_deg=15.0)
        )
        line = _body_metrics_line(self.meta_with_body(body))
        assert "posture 15.0° mean (50% upright, 2 frames)" in line

    def test_posture_mean_falls_back_to_angles(self):
        body = BodyMetrics(posture=PostureMetrics(spine_angles_deg=[1.0, 2.0]))
        line = _body_metrics_line(self.meta_with_body(body))
        assert "posture 1.5° mean (100% upright, 2 frames)" in line

    def test_gesture_variance_rounds_raw_precision_for_display(self):
        body = BodyMetrics(
            gesture=GestureMetrics(
                left_movements=[0.01],
                right_movements=[0.02],
                mean_movement=0.019999999999999997,
                movement_variance=0.02000000000000001,
                measurable_transitions=12,
            )
        )
        line = _body_metrics_line(self.meta_with_body(body))
        assert "gesture variance 0.0200 (12 transitions)" in line
        assert "0.02000000000000001" not in line

    @pytest.mark.parametrize(
        "body",
        [
            BodyMetrics(),
            BodyMetrics(
                eye_contact=EyeContactMetrics(),
                posture=PostureMetrics(),
                gesture=GestureMetrics(),
            ),
        ],
    )
    def test_unmeasurable_signals_shown_as_not_measurable(self, body):
        line = _body_metrics_line(self.meta_with_body(body))
        assert "eye contact not measurable this answer" in line
        assert "posture not measurable this answer" in line
        assert "gesture not measurable this answer" in line
        assert "0% (" not in line and "0.0000" not in line

    def test_body_none_on_converted_segment_is_honest_not_measured(self):
        line = _body_metrics_line(self.meta_with_body(None))
        assert line == "body analysis not measured this answer"

    def test_body_none_on_unconverted_segment_is_na(self):
        line = _body_metrics_line(self.meta_with_body(None, converted=False))
        assert line == "body analysis n/a (segment not normalized)"


class TestContentAndPersonaRendering:
    """Epic 8 / Story 44: the content half and the persona, read off ``AnswerResult``.

    The point of the story is that ``score=None`` covers two opposite situations,
    so each state is pinned here separately. A panel that rendered a single
    "not scored" line for all three would still pass a smoke test while quietly
    claiming a settled question was awaiting a re-run, and vice versa — which is
    the self-contradicting-verdict failure the rubric forbids.
    """

    @staticmethod
    def content_session(
        *,
        technical_depth: CompetencyScore,
        structure: CompetencyScore,
        ownership: CompetencyScore,
        overall: OverallScore,
        narrative: str | None = None,
        session_overall: OverallScore | None = None,
    ) -> Session:
        result = AnswerResult(
            answer_id="a_001",
            question_id="q_001",
            competencies=CompetencyScores(
                presence=CompetencyScore(score=4, evidence=["voice + body"]),
                communication=CompetencyScore(score=3, evidence=["WPM 150.0"]),
                technical_depth=technical_depth,
                structure=structure,
                ownership=ownership,
            ),
            overall=overall,
            narrative=narrative,
        )
        return session(
            SessionStatus.COMPLETED,
            answers=answers(("q_001", 0.0, 90.0)),
            results=[result],
            overall=session_overall if session_overall is not None else overall,
        )

    def test_scored_content_shows_score_band_and_evidence(self):
        s = self.content_session(
            technical_depth=CompetencyScore(score=3, evidence=["covered token bucket and burst"]),
            structure=CompetencyScore(score=2, evidence=["no explicit STAR opening"]),
            ownership=CompetencyScore(score=4, evidence=["owned the rollout"]),
            overall=OverallScore(
                delivery_score=3.5, full_score=3.0, full_coverage=1.0, recommendation="Yes"
            ),
        )
        md = results_markdown(s, bank())
        assert "**Technical Depth:** 3 — Yes" in md
        assert "covered token bucket and burst" in md
        assert "**Structure:** 2 — No / mixed" in md
        assert "no explicit STAR opening" in md
        assert "**Ownership:** 4 — Strong yes" in md
        assert "owned the rollout" in md

    def test_not_applicable_says_not_applicable_and_never_invents_a_number(self):
        note = (
            "Technical Depth: not applicable — behavioral question has no reference "
            "points to cover; graded on structure/ownership instead"
        )
        s = self.content_session(
            technical_depth=CompetencyScore(status=CompetencyStatus.NOT_APPLICABLE, note=note),
            structure=CompetencyScore(score=3, evidence=["situation, task, action, result"]),
            ownership=CompetencyScore(score=3, evidence=["named the decision I made"]),
            overall=OverallScore(
                delivery_score=3.5,
                full_score=3.0,
                full_coverage=0.7,
                recommendation="Yes",
            ),
        )
        md = results_markdown(s, bank())
        assert (
            "**Technical Depth:** not applicable — behavioral question has no reference points"
            in md
        )
        # The note restates the label and the verdict; neither may print twice.
        assert "not applicable — not applicable" not in md
        assert "Technical Depth: not applicable" not in md
        # A settled N/A must never be dressed up as a score.
        assert "**Technical Depth:** 0" not in md
        assert "**Technical Depth:** _" not in md

    def test_pending_never_renders_as_a_zero_or_a_claim_of_permanence(self):
        s = self.content_session(
            technical_depth=CompetencyScore(note="LLM required"),
            structure=CompetencyScore(note="LLM required"),
            ownership=CompetencyScore(note="LLM required"),
            overall=OverallScore(delivery_score=3.5),
        )
        md = results_markdown(s, bank())
        for label in ("Technical Depth", "Structure", "Ownership"):
            assert f"**{label}:** _LLM required_" in md
            assert f"**{label}:** 0 —" not in md
            assert f"**{label}:** not applicable" not in md
        assert "**Overall (delivery):** 3.5/4 (content scoring pending)" in md

    def test_full_score_with_recommendation_and_partial_coverage(self):
        s = self.content_session(
            technical_depth=CompetencyScore(status=CompetencyStatus.NOT_APPLICABLE, note="n/a"),
            structure=CompetencyScore(score=3),
            ownership=CompetencyScore(score=3),
            overall=OverallScore(
                delivery_score=3.5,
                full_score=3.0,
                full_coverage=0.7,
                recommendation="Yes",
            ),
        )
        md = results_markdown(s, bank())
        assert "**Overall:** 3.0/4 — Yes (over 70% of the rubric)" in md
        # A real verdict must not sit next to a pending claim of its own.
        assert "**Overall (delivery):** 3.5/4" not in md

    def test_delivery_only_line_survives_when_full_score_is_withheld(self):
        s = self.content_session(
            technical_depth=CompetencyScore(score=4),
            structure=CompetencyScore(note="LLM required"),
            ownership=CompetencyScore(score=4),
            overall=OverallScore(delivery_score=3.5),
        )
        md = results_markdown(s, bank())
        assert "**Overall (delivery):** 3.5/4 (content scoring pending)" in md
        assert "**Overall:**" not in md
        assert "delivery-only" not in md

    def test_narrative_renders_when_present(self):
        s = self.content_session(
            technical_depth=CompetencyScore(score=3),
            structure=CompetencyScore(score=3),
            ownership=CompetencyScore(score=3),
            overall=OverallScore(
                delivery_score=3.5, full_score=3.0, full_coverage=1.0, recommendation="Yes"
            ),
            narrative="You opened with a clear trade-off, then lost the thread in the middle.",
        )
        md = results_markdown(s, bank())
        assert "**Hiring manager review:** You opened with a clear trade-off" in md

    def test_missing_narrative_says_pending_not_nothing(self):
        s = self.content_session(
            technical_depth=CompetencyScore(score=3),
            structure=CompetencyScore(score=3),
            ownership=CompetencyScore(score=3),
            overall=OverallScore(
                delivery_score=3.5, full_score=3.0, full_coverage=1.0, recommendation="Yes"
            ),
            narrative=None,
        )
        md = results_markdown(s, bank())
        assert "**Hiring manager review:** _review pending" in md
        # A full score plus a missing review must not read as a finished debrief.
        assert "**Hiring manager review:** \n" not in md

    def test_full_coverage_omits_the_coverage_note(self):
        s = self.content_session(
            technical_depth=CompetencyScore(score=4),
            structure=CompetencyScore(score=4),
            ownership=CompetencyScore(score=4),
            overall=OverallScore(
                delivery_score=3.5, full_score=4.0, full_coverage=1.0, recommendation="Strong hire"
            ),
            session_overall=OverallScore(
                delivery_score=3.5, full_score=4.0, full_coverage=1.0, recommendation="Strong hire"
            ),
        )
        md = results_markdown(s, bank())
        assert "**Overall:** 4.0/4 — Strong hire" in md
        assert "**Full score:** 4.0/4 — Strong hire" in md
        assert "of the rubric" not in md
        assert "content scoring pending" not in md

    def test_session_headline_drops_pending_once_content_is_scored(self):
        scored = OverallScore(
            delivery_score=3.5, full_score=3.0, full_coverage=1.0, recommendation="Yes"
        )
        s = self.content_session(
            technical_depth=CompetencyScore(score=3),
            structure=CompetencyScore(score=3),
            ownership=CompetencyScore(score=3),
            overall=scored,
            session_overall=scored,
        )
        assert "content scoring pending" not in results_markdown(s, bank())

    def test_session_headline_keeps_pending_while_any_answer_is_pending(self):
        scored = OverallScore(
            delivery_score=3.5, full_score=3.0, full_coverage=1.0, recommendation="Yes"
        )
        md = results_markdown(
            self.content_session(
                technical_depth=CompetencyScore(score=3),
                structure=CompetencyScore(score=3),
                ownership=CompetencyScore(note="LLM required"),
                overall=scored,
                session_overall=scored,
            ),
            bank(),
        )
        # Session rolled up over resolved answers, but one answer is still open.
        assert "**Full score:** 3.0/4 — Yes" in md
        assert "**Delivery:** 3.5/4 (content scoring pending)" in md

    def test_mixed_session_keeps_each_answer_its_own_state(self):
        """The honesty this story exists for: one answer scored, one still open."""
        scored = AnswerResult(
            answer_id="a_001",
            question_id="q_001",
            competencies=CompetencyScores(
                presence=CompetencyScore(score=4),
                communication=CompetencyScore(score=3),
                technical_depth=CompetencyScore(score=3, evidence=["covered the burst case"]),
                structure=CompetencyScore(score=3),
                ownership=CompetencyScore(score=3),
            ),
            overall=OverallScore(
                delivery_score=3.5, full_score=3.0, full_coverage=1.0, recommendation="Yes"
            ),
            narrative="Solid answer; the rollout risk was yours to own and it was.",
        )
        pending = AnswerResult(
            answer_id="a_002",
            question_id="q_002",
            competencies=CompetencyScores(
                presence=CompetencyScore(score=2),
                communication=CompetencyScore(score=2),
                technical_depth=CompetencyScore(note="LLM required"),
                structure=CompetencyScore(note="LLM required"),
                ownership=CompetencyScore(note="LLM required"),
            ),
            overall=OverallScore(delivery_score=2.0),
            narrative=None,
        )
        s = session(
            SessionStatus.COMPLETED,
            answers=answers(("q_001", 0.0, 90.0), ("q_002", 90.0, 180.0)),
            results=[scored, pending],
            overall=OverallScore(delivery_score=2.75, recommendation="delivery-only"),
        )
        md = results_markdown(s, bank())
        assert "**Technical Depth:** 3 — Yes" in md
        assert "covered the burst case" in md
        assert "**Overall:** 3.0/4 — Yes" in md
        assert "**Overall (delivery):** 2.0/4 (content scoring pending)" in md
        assert "**Delivery:** 2.8/4 (content scoring pending)" in md
        assert "**Full score:**" not in md
        # The rubric contract's literal placeholder never reaches the user.
        assert "delivery-only" not in md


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
