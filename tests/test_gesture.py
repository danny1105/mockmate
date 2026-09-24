"""Epic 5 / Story 25a: per-transition hand movement (gesture/fidget) measurement.

Hermetic — synthetic :class:`FrameLandmarks`, never MediaPipe or video. Each
measured observation is one hand's wrist displacement between two consecutive
sampled frames where that hand was present in both; both hands pool into a
single mean + population variance. Present-but-still counts as ``0.0``, an
absent hand is skipped. Measurement only — no band, no "too fidgety" judgment,
no rubric/``fidget_variance_max`` here (that is Story 27). Story 25b covers the
``analyze_gesture`` segment adapter and pipeline stage.
"""

from __future__ import annotations

import pytest

from mockmate.models import FrameLandmarks, GestureMetrics, Landmark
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
    """Three frames backing the pooling assertion: pair 1 moves the left hand
    0.1 (right still), pair 2 moves the right hand 0.3 (left still) → pooled
    [0.1, 0.0, 0.0, 0.3]: mean 0.1, population variance 0.015, 2 transitions.
    """
    return [
        frame(_hand(0.5, 0.5), _hand(0.5, 0.5), t=0.0),
        frame(_hand(0.6, 0.5), _hand(0.5, 0.5), t=0.2),
        frame(_hand(0.6, 0.5), _hand(0.8, 0.5), t=0.4),
    ]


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
