"""Epic 5 / Story 24: trunk-lean (posture) angles from the cached pose landmarks.

Hermetic — synthetic :class:`FrameLandmarks`, never MediaPipe or video. A torso
whose hip→shoulder spine axis sits on the image vertical is 0°; leaning the hips
sideways (|dx| on the spine) reads a lean angle symmetric left/right. Unusable
poses leave the denominator. Measurement only — no band, no "% upright", no
rubric/``posture_angle_ok`` judgment here (that is Story 27).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mockmate.models import (
    AnswerMeta,
    BodyMetrics,
    EyeContactMetrics,
    FrameLandmarks,
    Landmark,
    PostureMetrics,
    TranscriptionResult,
    VoiceMetrics,
)
from mockmate.perception import body

# Fixture geometry (normalized). Shoulder pair spans 0.20 centered on x=0.50 at
# y=0.45; the hip pair sits 0.30 below (hip_dy=0.30) and may drift sideways by
# ``torso_dx``. Pose indices: 11/12 shoulders, 23/24 hips (MediaPipe Pose).
_SHOULDER_Y = 0.45
_SHOULDER_LEFT = (0.40, _SHOULDER_Y)
_SHOULDER_RIGHT = (0.60, _SHOULDER_Y)


def _pose(torso_dx: float = 0.0, hip_dy: float = 0.30, n: int = 25) -> list[Landmark]:
    """A pose skeleton of ``n`` landmarks with shoulder/hip slots populated."""
    hip_y = _SHOULDER_Y + hip_dy
    hips = {23: (0.46 + torso_dx, hip_y), 24: (0.54 + torso_dx, hip_y)}
    pose = [Landmark(x=0.0, y=0.0) for _ in range(n)]
    for index in (11, 12, 23, 24):
        if index < n:
            if index in (11, 12):
                x, y = _SHOULDER_LEFT if index == 11 else _SHOULDER_RIGHT
            else:
                x, y = hips[index]
            pose[index] = Landmark(x=x, y=y)
    return pose


def frame(pose: list[Landmark] | None, t: float = 0.0) -> FrameLandmarks:
    return FrameLandmarks(t_seconds=t, pose=pose or [])


def make_meta(tmp_path: Path, body_metrics: BodyMetrics | None = None) -> AnswerMeta:
    """An answer whose landmark cache exists (written), wired to a meta."""
    frames = [
        frame(_pose(), t=0.0),  # upright: 0°
        frame(_pose(torso_dx=0.30), t=0.2),  # lean 45°
        frame(_pose(), t=0.4),
    ]
    path = tmp_path / "a_001.landmarks.jsonl"
    body.write_landmarks(frames, path)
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


class TestMeasurePosture:
    def test_upright_frames_are_zero_degrees(self):
        metrics = body.measure_posture([frame(_pose()), frame(_pose(), t=0.2)])
        assert metrics.spine_angles_deg == [0.0, 0.0]
        assert metrics.mean_angle_deg == 0.0
        assert metrics.measurable_frames == 2

    def test_left_and_right_leans_are_symmetric(self):
        # |dx| = 0.30 over dy = 0.30 → atan2(0.30, 0.30) = 45° either side.
        metrics = body.measure_posture(
            [frame(_pose(torso_dx=0.30)), frame(_pose(torso_dx=-0.30))]
        )
        assert metrics.spine_angles_deg == pytest.approx([45.0, 45.0])
        assert metrics.mean_angle_deg == pytest.approx(45.0)
        assert metrics.measurable_frames == 2

    def test_mixed_lean_aggregates_to_mean(self):
        metrics = body.measure_posture([frame(_pose()), frame(_pose(torso_dx=0.30))])
        assert metrics.spine_angles_deg == pytest.approx([0.0, 45.0])
        assert metrics.mean_angle_deg == pytest.approx(22.5)
        assert metrics.measurable_frames == 2

    def test_small_lean_records_its_angle_tolerantly(self):
        # dx = 0.05 over dy = 0.30 → atan2(0.05, 0.30) ≈ 9.46°.
        metrics = body.measure_posture([frame(_pose(torso_dx=0.05))])
        assert metrics.spine_angles_deg[0] == pytest.approx(9.4623, abs=1e-3)
        assert metrics.mean_angle_deg == pytest.approx(9.5, abs=1e-1)
        assert metrics.measurable_frames == 1

    def test_horizontal_torso_reads_as_full_lean(self):
        # dy → 0 keeps the angle meaningful: 90° (torso sideways to the camera).
        metrics = body.measure_posture([frame(_pose(torso_dx=0.30, hip_dy=0.0))])
        assert metrics.spine_angles_deg[0] == pytest.approx(90.0)

    def test_no_pose_is_unmeasurable_not_failed(self):
        metrics = body.measure_posture([frame([]), frame(None, t=1.0)])
        assert metrics.mean_angle_deg is None
        assert metrics.spine_angles_deg == []
        assert metrics.measurable_frames == 0

    def test_partial_pose_is_unmeasurable(self):
        partial = frame(_pose(n=24))  # missing hip index 24
        metrics = body.measure_posture([partial, frame(_pose())])
        assert metrics.mean_angle_deg == 0.0
        assert metrics.measurable_frames == 1
        assert metrics.spine_angles_deg == [0.0]

    def test_roundtrips_through_dict(self):
        metrics = PostureMetrics(
            spine_angles_deg=[0.0, 45.0], mean_angle_deg=22.5, measurable_frames=2
        )
        assert PostureMetrics.from_dict(metrics.to_dict()) == metrics


class TestAnalyzePosture:
    def test_sets_posture_preserving_body_voice_and_transcript(self, tmp_path):
        meta = make_meta(
            tmp_path,
            BodyMetrics(
                sample_fps=5.0,
                frame_count=3,
                eye_contact=EyeContactMetrics(
                    eye_contact_percent=66.7, looked_frames=2, measurable_frames=3
                ),
            ),
        ).model_copy(
            update={
                "voice": VoiceMetrics(),
                "transcript": TranscriptionResult(text="hi", words=[]),
            }
        )
        updated = body.analyze_posture(meta)
        assert updated.body is not None and updated.body.posture is not None
        assert updated.body.posture.mean_angle_deg == 15.0
        assert updated.body.posture.measurable_frames == 3
        assert len(updated.body.posture.spine_angles_deg) == 3
        assert updated.body.sample_fps == 5.0 and updated.body.frame_count == 3
        assert updated.body.eye_contact is meta.body.eye_contact  # Story 23 field kept
        assert updated.voice is meta.voice
        assert updated.transcript is meta.transcript
        assert updated.body is not meta.body  # frozen copy, not mutation

    def test_without_existing_body_creates_metrics_only(self, tmp_path):
        updated = body.analyze_posture(make_meta(tmp_path))
        assert updated.body is not None and updated.body.posture is not None
        assert updated.body.posture.mean_angle_deg == 15.0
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
            body.analyze_posture(meta)

    def test_raises_when_cache_file_missing(self, tmp_path):
        meta = make_meta(tmp_path).model_copy(
            update={"landmarks_path": str(tmp_path / "gone.landmarks.jsonl")}
        )
        with pytest.raises(FileNotFoundError, match="no landmark cache"):
            body.analyze_posture(meta)
