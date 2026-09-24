"""Epic 5 / Story 23: eye-contact estimation from the cached face mesh.

Hermetic — synthetic :class:`FrameLandmarks`, never MediaPipe or video. A
frontal face (nose centered on the eye-midpoint, ~0.7 eye widths below the eye
line) is "looking"; a nose yawed past the horizontal tolerance or pitched down
past the vertical one is not. Unusable faces leave the denominator. Measurement
only — no rubric/``eye_contact_target`` judgment here.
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
    TranscriptionResult,
    VoiceMetrics,
)
from mockmate.perception import body

# Fixture geometry (normalized): eye width 0.12, eye line y=0.40, nose
# tip (0.50, 0.48) centered and ~0.67 widths below the eyes — frontal.
_EYE_Y = 0.40
_EYE_W = 0.12
_LE_X = 0.56
_RE_X = 0.44
_NOSE_FRONTAL = (0.50, 0.48)


def _facial(nose: tuple[float, float] = _NOSE_FRONTAL, n: int = 264) -> list[Landmark]:
    """A face mesh of ``n`` landmarks with the nose/eye-corner slots populated."""
    slots = {1: nose, 33: (_LE_X, _EYE_Y), 263: (_RE_X, _EYE_Y)}
    face = [Landmark(x=0.0, y=0.0) for _ in range(n)]
    for index, (x, y) in slots.items():
        if index < n:
            face[index] = Landmark(x=x, y=y)
    return face


def frame(face: list[Landmark] | None, t: float = 0.0) -> FrameLandmarks:
    return FrameLandmarks(t_seconds=t, face=face or [])


def make_meta(tmp_path: Path, body_metrics: BodyMetrics | None = None) -> AnswerMeta:
    """An answer whose landmark cache exists (written), wired to a meta."""
    frames = [
        frame(_facial(), t=0.0),
        frame(_facial(nose=(0.50, 0.55)), t=0.2),  # looking down at notes
        frame(_facial(), t=0.4),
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


class TestMeasureEyeContact:
    def test_all_frontal_is_100_percent(self):
        metrics = body.measure_eye_contact([frame(_facial()) for _ in range(4)])
        assert metrics.eye_contact_percent == 100.0
        assert metrics.looked_frames == 4
        assert metrics.measurable_frames == 4

    def test_mixed_frames_aggregate_to_percent(self):
        frames = [
            frame(_facial()),
            frame(_facial(nose=(0.50, 0.55))),  # pitched down -> not looking
            frame(_facial()),
            frame(_facial()),
        ]
        metrics = body.measure_eye_contact(frames)
        assert metrics.eye_contact_percent == 75.0
        assert metrics.looked_frames == 3
        assert metrics.measurable_frames == 4

    def test_yaw_and_pitch_deflections_are_not_looking(self):
        # yaw 0.167 > 0.1 tolerance; pitch 1.25 > 1.0 tolerance
        metrics = body.measure_eye_contact(
            [frame(_facial(nose=(0.52, 0.48))), frame(_facial(nose=(0.50, 0.55)))]
        )
        assert metrics.eye_contact_percent == 0.0
        assert metrics.looked_frames == 0
        assert metrics.measurable_frames == 2

    def test_tolerances_are_injectable(self):
        turned = frame(_facial(nose=(0.52, 0.48)))  # yaw 0.167
        strict = body.measure_eye_contact([turned], max_nose_offset_x=0.1)
        wide = body.measure_eye_contact([turned], max_nose_offset_x=0.2)
        assert strict.eye_contact_percent == 0.0
        assert wide.eye_contact_percent == 100.0

    def test_tolerance_edge_is_inclusive(self):
        nose_y = 0.52  # drop = 1.0; "<= edge", same float arithmetic both sides
        f = frame(_facial(nose=(0.50, nose_y)))
        edge = (nose_y - _EYE_Y) / _EYE_W
        assert body.measure_eye_contact([f], max_nose_drop_y=edge).eye_contact_percent == 100.0
        assert body.measure_eye_contact([f], max_nose_drop_y=edge - 1e-9).eye_contact_percent == 0.0

    def test_vertical_axis_is_one_sided(self):
        # Chin up (nose above the eye line) is not flagged: rare in interviews.
        metrics = body.measure_eye_contact([frame(_facial(nose=(0.50, 0.32)))])
        assert metrics.eye_contact_percent == 100.0

    def test_no_face_is_unmeasurable_not_failed(self):
        metrics = body.measure_eye_contact([frame([]), frame([]), frame([], t=1.0)])
        assert metrics.eye_contact_percent is None
        assert metrics.looked_frames == 0
        assert metrics.measurable_frames == 0

    def test_unusable_faces_are_unmeasurable(self):
        # partial face (n=100 < 264): the eye-corner landmark is missing.
        partial = frame(_facial(n=100))
        collapsed = _facial(n=264)
        collapsed[33] = Landmark(x=0.50, y=_EYE_Y)
        collapsed[263] = Landmark(x=0.50, y=_EYE_Y)  # zero eye width
        metrics = body.measure_eye_contact([partial, frame(collapsed)])
        assert metrics.eye_contact_percent is None
        assert metrics.looked_frames == 0
        assert metrics.measurable_frames == 0

    def test_roundtrips_through_dict(self):
        metrics = EyeContactMetrics(eye_contact_percent=66.7, looked_frames=2, measurable_frames=3)
        assert EyeContactMetrics.from_dict(metrics.to_dict()) == metrics


class TestAnalyzeEyeContact:
    def test_sets_eye_contact_preserving_body_and_voice(self, tmp_path):
        meta = make_meta(tmp_path, BodyMetrics(sample_fps=5.0, frame_count=3)).model_copy(
            update={
                "voice": VoiceMetrics(),
                "transcript": TranscriptionResult(text="hi", words=[]),
            }
        )
        updated = body.analyze_eye_contact(meta)
        assert updated.body is not None and updated.body.eye_contact is not None
        assert updated.body.eye_contact.eye_contact_percent == 66.7
        assert updated.body.eye_contact.looked_frames == 2
        assert updated.body.eye_contact.measurable_frames == 3
        assert updated.body.sample_fps == 5.0 and updated.body.frame_count == 3
        assert updated.voice is meta.voice
        assert updated.transcript is meta.transcript
        assert updated.body is not meta.body  # frozen copy, not mutation

    def test_without_existing_body_creates_metrics_only(self, tmp_path):
        updated = body.analyze_eye_contact(make_meta(tmp_path))
        assert updated.body is not None and updated.body.eye_contact is not None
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
            body.analyze_eye_contact(meta)

    def test_raises_when_cache_file_missing(self, tmp_path):
        meta = make_meta(tmp_path).model_copy(
            update={"landmarks_path": str(tmp_path / "gone.landmarks.jsonl")}
        )
        with pytest.raises(FileNotFoundError, match="no landmark cache"):
            body.analyze_eye_contact(meta)
