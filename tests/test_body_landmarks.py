"""Epic 5 / Story 22a: landmark extraction from a sampled video.

Hermetic — synthetic cv2 clip in ``tmp_path`` + a fake duck-typed engine, so
no MediaPipe checkpoint is touched. The segment adapter ships in Story 22b.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

from mockmate.models import FrameLandmarks, Landmark
from mockmate.perception import body


def mm_lm(x: float, y: float, z: float = 0.0, visibility: float | None = 0.9):
    """A fake MediaPipe NormalizedLandmark-shaped object."""
    return SimpleNamespace(x=x, y=y, z=z, visibility=visibility)


def mm_result(face=None, pose=None, left_hand=None, right_hand=None) -> SimpleNamespace:
    """A fake HolisticLandmarkerResult-shaped object."""
    return SimpleNamespace(
        face_landmarks=face,
        pose_landmarks=pose,
        left_hand_landmarks=left_hand,
        right_hand_landmarks=right_hand,
    )


class FakeEngine:
    """Duck-typed ``detect_for_video`` that calls back the MediaPipe result shape."""

    def __init__(self, result) -> None:
        self.result = result
        self.calls: list[dict] = []

    def detect_for_video(self, image, timestamp_ms: int):
        self.calls.append({"timestamp_ms": timestamp_ms, "w": image.width, "h": image.height})
        return self.result


def make_clip(path: str | Path, n_frames: int = 10, fps: float = 20.0) -> None:
    """Write a solid-color n-frame clip at ``fps`` (MJPG/avi — reliable frames)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    assert writer.isOpened(), "cv2 could not open a synthetic clip writer"
    for _ in range(n_frames):
        writer.write(_frame())
    writer.release()


def _frame():
    import numpy as np

    return np.full((48, 64, 3), 120, dtype=np.uint8)


class TestExtractLandmarks:
    def test_samples_at_fps_and_records_timestamps(self, tmp_path):
        clip = tmp_path / "a_001.avi"
        make_clip(clip)
        engine = FakeEngine(mm_result(face=[mm_lm(0.1, 0.2), mm_lm(0.3, 0.4)]))
        frames = body.extract_landmarks(clip, engine=engine, sample_fps=5.0)
        # 20 fps / 5 fps → step 4 → indices 0, 4, 8
        assert len(frames) == 3
        assert [f.t_seconds for f in frames] == [0.0, 0.2, 0.4]
        assert [calls["timestamp_ms"] for calls in engine.calls] == [0, 200, 400]
        assert [calls["w"] for calls in engine.calls] == [64, 64, 64]
        face = frames[1].face
        assert [lm.x for lm in face] == [0.1, 0.3]
        assert [lm.y for lm in face] == [0.2, 0.4]

    def test_no_detection_maps_to_empty_lists(self, tmp_path):
        clip = tmp_path / "a_001.avi"
        make_clip(clip)
        frames = body.extract_landmarks(clip, engine=FakeEngine(mm_result()), sample_fps=5.0)
        assert all(f.face == [] and f.pose == [] for f in frames)
        assert all(f.left_hand == [] and f.right_hand == [] for f in frames)

    def test_missing_video_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="no video segment"):
            body.extract_landmarks(tmp_path / "gone.mp4", engine=FakeEngine(mm_result()))

    def test_visibility_none_tolerated(self, tmp_path):
        clip = tmp_path / "a_001.avi"
        make_clip(clip)
        engine = FakeEngine(mm_result(pose=[mm_lm(0.5, 0.5, visibility=None)]))
        frames = body.extract_landmarks(clip, engine=engine, sample_fps=5.0)
        assert frames[0].pose[0].visibility is None
        assert frames[0].pose[0].z == 0.0


class TestWriteLoad:
    def test_roundtrip_is_exact(self, tmp_path):
        frames = [
            FrameLandmarks(
                t_seconds=1.25,
                face=[Landmark(x=0.1, y=0.2, z=-0.01, visibility=0.95)],
                right_hand=[Landmark(x=0.7, y=0.8)],
            )
        ]
        path = tmp_path / "a_001.landmarks.jsonl"
        body.write_landmarks(frames, path)
        assert body.load_landmarks(path) == frames

    def test_load_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="no landmark cache"):
            body.load_landmarks(tmp_path / "gone.jsonl")

    def test_creates_parent_directories(self, tmp_path):
        path = tmp_path / "nested" / "a_001.landmarks.jsonl"
        body.write_landmarks([], path)
        assert path.is_file()
