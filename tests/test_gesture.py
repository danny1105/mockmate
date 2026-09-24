"""Epic 5 / Story 25: per-transition hand movement (gesture/fidget) measurement.

Hermetic — synthetic :class:`FrameLandmarks`, never MediaPipe or video. Each
measured observation is one hand's wrist displacement between two consecutive
sampled frames where that hand was present in both; both hands pool into a
single mean + population variance. Present-but-still counts as ``0.0``, an
absent hand is skipped. Measurement only — no band, no "too fidgety" judgment,
no rubric/``fidget_variance_max`` here (that is Story 27). Story 25a covered
``measure_gesture``; this covers the ``analyze_gesture`` adapter (25b).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mockmate.models import (
    AnswerMeta,
    BodyMetrics,
    EyeContactMetrics,
    FrameLandmarks,
    GestureMetrics,
    Landmark,
    PostureMetrics,
    TranscriptionResult,
    VoiceMetrics,
)
from mockmate.perception import body


# Fixture hands: a 21-landmark MediaPipe hand whose wrist (index 0) is placed
# at (x, y); the other landmarks are inert placeholders.
def _hand(x: float, y: float, n: int = 21) -> list[Landmark]:
    hand = [Landmark(x=0.0, y=0.0) for _ in range(n)]
    hand[0] = Landmark(x=x, y=y)
    return hand


def frame(
    left: list[Landmark] | None = None,
    right: list[Landmark] | None = None,
    t: float = 0.0,
) -> FrameLandmarks:
    return FrameLandmarks(t_seconds=t, left_hand=left or [], right_hand=right or [])


def examples() -> list[FrameLandmarks]:
    """Three frames backing the pooling/roundtrip assertions: pair 1 moves the
    left hand 0.1 (right still), pair 2 moves the right hand 0.3 (left still) →
    pooled [0.1, 0.0, 0.0, 0.3]: mean 0.1, population variance 0.015,
    2 measurable transitions.
    """
    return [
        frame(_hand(0.5, 0.5), _hand(0.5, 0.5), t=0.0),
        frame(_hand(0.6, 0.5), _hand(0.5, 0.5), t=0.2),
        frame(_hand(0.6, 0.5), _hand(0.8, 0.5), t=0.4),
    ]


def make_meta(tmp_path: Path, body_metrics: BodyMetrics | None = None) -> AnswerMeta:
    """An answer whose landmark cache exists (written), wired to a meta."""
    path = tmp_path / "a_001.landmarks.jsonl"
    body.write_landmarks(examples(), path)
    return AnswerMeta(
        answer_id="a_001",
        question_id="q_001",
        start_ts=0.0,
        end_ts=0.6,
        audio_path=str(tmp_path / "a_001.wav"),
        video_path=str(tmp_path / "a_001.mp4"),
        landmarks_path=str(path),
        body=body_metrics,
    )


class TestMeasureGesture:
    def test_no_movement_is_zero(self):
        metrics = body.measure_gesture(
            [frame(_hand(0.5, 0.5), _hand(0.5, 0.5)) for _ in range(3)]
        )
        assert metrics.left_movements == [0.0, 0.0]
        assert metrics.right_movements == [0.0, 0.0]
        assert metrics.mean_movement == 0.0
        assert metrics.movement_variance == 0.0
        assert metrics.measurable_transitions == 2

    def test_moving_hand_records_displacements(self):
        metrics = body.measure_gesture(
            [
                frame(None, _hand(0.5, 0.5)),
                frame(None, _hand(0.6, 0.5)),
                frame(None, _hand(0.7, 0.5)),
            ]
        )
        assert metrics.right_movements == pytest.approx([0.1, 0.1])
        assert metrics.left_movements == []
        assert metrics.mean_movement == pytest.approx(0.1)
        assert metrics.measurable_transitions == 2

    def test_diagonal_displacement(self):
        # sqrt(0.3^2 + 0.4^2) = 0.5.
        metrics = body.measure_gesture([frame(_hand(0.0, 0.0)), frame(_hand(0.3, 0.4))])
        assert metrics.left_movements == [pytest.approx(0.5)]
        assert metrics.mean_movement == pytest.approx(0.5)
        assert metrics.measurable_transitions == 1

    def test_pools_both_hands_into_variance(self):
        metrics = body.measure_gesture(examples())
        assert metrics.left_movements == pytest.approx([0.1, 0.0])
        assert metrics.right_movements == pytest.approx([0.0, 0.3])
        assert metrics.mean_movement == pytest.approx(0.1)
        assert metrics.movement_variance == pytest.approx(0.015)
        assert metrics.measurable_transitions == 2

    def test_still_hand_contributes_zero(self):
        # pooled [0.0, 0.2]: mean 0.1, population variance 0.01.
        metrics = body.measure_gesture(
            [frame(_hand(0.5, 0.5), _hand(0.5, 0.5)), frame(_hand(0.5, 0.5), _hand(0.7, 0.5))]
        )
        assert metrics.left_movements == [0.0]
        assert metrics.right_movements == [pytest.approx(0.2)]
        assert metrics.mean_movement == pytest.approx(0.1)
        assert metrics.movement_variance == pytest.approx(0.01)
        assert metrics.measurable_transitions == 1

    def test_missing_hand_skips_that_transition(self):
        # Left hand drops out of frame 2; right hand still tracks both frames.
        metrics = body.measure_gesture(
            [
                frame(_hand(0.5, 0.5), _hand(0.5, 0.5)),
                frame(None, _hand(0.8, 0.5)),
            ]
        )
        assert metrics.left_movements == []
        assert metrics.right_movements == [pytest.approx(0.3)]
        assert metrics.mean_movement == pytest.approx(0.3)
        assert metrics.measurable_transitions == 1

    def test_single_frame_is_unmeasurable(self):
        metrics = body.measure_gesture([frame(_hand(0.5, 0.5), _hand(0.5, 0.5))])
        assert metrics.mean_movement is None
        assert metrics.movement_variance is None
        assert metrics.left_movements == []
        assert metrics.right_movements == []
        assert metrics.measurable_transitions == 0

    def test_no_hands_is_unmeasurable_not_failed(self):
        metrics = body.measure_gesture([frame(), frame(None, t=1.0)])
        assert metrics.mean_movement is None
        assert metrics.movement_variance is None
        assert metrics.measurable_transitions == 0

    def test_roundtrips_through_dict(self):
        metrics = GestureMetrics(
            left_movements=[0.1, 0.0],
            right_movements=[0.0, 0.3],
            mean_movement=0.1,
            movement_variance=0.015,
            measurable_transitions=2,
        )
        assert GestureMetrics.from_dict(metrics.to_dict()) == metrics


class TestAnalyzeGesture:
    def test_sets_gesture_preserving_body_and_voice(self, tmp_path):
        meta = make_meta(
            tmp_path,
            BodyMetrics(
                sample_fps=5.0,
                frame_count=3,
                eye_contact=EyeContactMetrics(
                    eye_contact_percent=66.7, looked_frames=2, measurable_frames=3
                ),
                posture=PostureMetrics(
                    spine_angles_deg=[0.0, 45.0], mean_angle_deg=22.5, measurable_frames=2
                ),
            ),
        ).model_copy(
            update={
                "voice": VoiceMetrics(),
                "transcript": TranscriptionResult(text="hi", words=[]),
            }
        )
        updated = body.analyze_gesture(meta)
        assert updated.body is not None and updated.body.gesture is not None
        assert updated.body.gesture.mean_movement == pytest.approx(0.1)
        assert updated.body.gesture.movement_variance == pytest.approx(0.015)
        assert updated.body.gesture.measurable_transitions == 2
        assert updated.body.sample_fps == 5.0 and updated.body.frame_count == 3
        assert updated.body.eye_contact is meta.body.eye_contact  # Story 23 field kept
        assert updated.body.posture is meta.body.posture  # Story 24 field kept
        assert updated.voice is meta.voice
        assert updated.transcript is meta.transcript
        assert updated.body is not meta.body  # frozen copy, not mutation

    def test_without_existing_body_creates_metrics_only(self, tmp_path):
        updated = body.analyze_gesture(make_meta(tmp_path))
        assert updated.body is not None and updated.body.gesture is not None
        assert updated.body.gesture.mean_movement == pytest.approx(0.1)
        assert updated.body.sample_fps == 0.0 and updated.body.frame_count == 0

    def test_raises_when_no_landmark_cache(self, tmp_path):
        meta = AnswerMeta(
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=0.6,
            audio_path=str(tmp_path / "a_001.wav"),
            video_path=str(tmp_path / "a_001.mp4"),
        )
        with pytest.raises(ValueError, match="no landmarks"):
            body.analyze_gesture(meta)

    def test_raises_when_cache_file_missing(self, tmp_path):
        meta = make_meta(tmp_path).model_copy(
            update={"landmarks_path": str(tmp_path / "gone.landmarks.jsonl")}
        )
        with pytest.raises(FileNotFoundError, match="no landmark cache"):
            body.analyze_gesture(meta)
