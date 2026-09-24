"""Epic 5 / Stories 22a–22b: mediapipe landmark extraction + segment adapter.

Hermetic — synthetic cv2 clip in ``tmp_path`` + a fake duck-typed engine, so
no MediaPipe checkpoint is touched. 22a covers extraction + the JSONL cache;
22b covers the ``analyze_landmarks`` adapter, config defaults, and the
missing-model error.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

from mockmate.config import Settings
from mockmate.models import AnswerMeta, FrameLandmarks, Landmark, VoiceMetrics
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


class StrictEngine:
    """Fake VIDEO-mode engine that raises like MediaPipe when timestamps regress.

    The real ``HolisticLandmarker`` keeps the last ``timestamp_ms`` it handled
    and rejects any later, equal, or earlier value — this fake mirrors that
    contract so a regression in ``extract_landmarks`` fails the tests exactly
    the way production fails.
    """

    def __init__(self) -> None:
        self.last: int | None = None
        self.calls: list[int] = []

    def detect_for_video(self, image, timestamp_ms: int):
        if self.last is not None and timestamp_ms <= self.last:
            raise ValueError("Input timestamp must be monotonically increasing.")
        self.last = timestamp_ms
        self.calls.append(timestamp_ms)
        return mm_result()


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


def meta(video_path: str | Path, **kwargs) -> AnswerMeta:
    return AnswerMeta(
        answer_id="a_001",
        question_id="q_001",
        start_ts=0.0,
        end_ts=2.0,
        audio_path="/media/a_001.wav",
        video_path=str(video_path),
        **kwargs,
    )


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


class TestAnalyzeLandmarks:
    def test_sets_path_and_light_body(self, tmp_path):
        clip = tmp_path / "a_001.avi"
        make_clip(clip)
        engine = FakeEngine(mm_result(face=[mm_lm(0.1, 0.2)]))
        updated = body.analyze_landmarks(meta(clip), engine=engine, sample_fps=5.0)
        assert updated.landmarks_path == str(tmp_path / "a_001.landmarks.jsonl")
        assert (tmp_path / "a_001.landmarks.jsonl").is_file()
        assert updated.body is not None
        assert updated.body.sample_fps == 5.0 and updated.body.frame_count == 3

    def test_body_keeps_session_payload_light(self, tmp_path):
        clip = tmp_path / "a_001.avi"
        make_clip(clip)
        engine = FakeEngine(mm_result(face=[mm_lm(0.1, 0.2)]))
        updated = body.analyze_landmarks(meta(clip), engine=engine, sample_fps=5.0)
        dumped = updated.body.to_dict()
        assert set(dumped) == {"sample_fps", "frame_count", "eye_contact", "posture", "gesture"}
        raw = (tmp_path / "a_001.landmarks.jsonl").read_text().splitlines()
        assert len(raw) == updated.body.frame_count

    def test_preserves_existing_voice(self, tmp_path):
        clip = tmp_path / "a_001.avi"
        make_clip(clip)
        with_voice = meta(clip, voice=VoiceMetrics())
        updated = body.analyze_landmarks(with_voice, engine=FakeEngine(mm_result()))
        assert updated.voice is with_voice.voice
        assert updated.body is not None and updated.body.frame_count == 3

    def test_uses_settings_sample_fps_by_default(self, tmp_path, monkeypatch):
        clip = tmp_path / "a_001.avi"
        make_clip(clip)
        settings = Settings(body_landmarker_model="model.task", video_sample_fps=10)
        monkeypatch.setattr(body, "get_settings", lambda: settings)
        engine = FakeEngine(mm_result())
        updated = body.analyze_landmarks(meta(clip), engine=engine)
        # 20 fps / 10 fps → step 2 → indices 0, 2, 4, 6, 8
        assert updated.body is not None and updated.body.frame_count == 5
        assert updated.body.sample_fps == 10.0

    def test_defaults_to_configured_engine(self, tmp_path, monkeypatch):
        clip = tmp_path / "a_001.avi"
        make_clip(clip)
        spy = FakeEngine(mm_result())
        monkeypatch.setattr(body, "_default_engine", lambda: spy)
        updated = body.analyze_landmarks(meta(clip))
        assert updated.body is not None and updated.body.frame_count == 3
        assert len(spy.calls) == 3


class TestMonotonicEngine:
    def test_wrapper_bumps_only_when_candidate_regresses(self):
        strict = StrictEngine()
        engine = body._MonotonicEngine(strict)
        engine.detect_for_video(None, timestamp_ms=0)
        engine.detect_for_video(None, timestamp_ms=400)
        engine.detect_for_video(None, timestamp_ms=100)
        assert strict.calls == [0, 400, 401]

    def test_shared_engine_second_answer_keeps_moving_forward(self, tmp_path):
        clip_a = tmp_path / "a_001.avi"
        make_clip(clip_a)
        clip_b = tmp_path / "a_002.avi"
        make_clip(clip_b)
        strict = StrictEngine()
        engine = body._MonotonicEngine(strict)
        frames_a = body.extract_landmarks(clip_a, engine=engine, sample_fps=5.0)
        frames_b = body.extract_landmarks(clip_b, engine=engine, sample_fps=5.0)
        # one shared engine, two answers: answer 1 uses candidates 0/200/400,
        # answer 2 restarts at 0 but must keep moving past answer 1's last ts
        assert len(frames_a) == len(frames_b) == 3
        assert strict.calls == [0, 200, 400, 401, 402, 403]
        assert all(b > a for a, b in zip(strict.calls, strict.calls[1:]))

    def test_degenerate_fps_container_still_emits_monotonic_timestamps(self, tmp_path):
        clip = tmp_path / "deg.avi"
        make_clip(clip, n_frames=1001, fps=1000.0)
        strict = StrictEngine()
        engine = body._MonotonicEngine(strict)
        frames = body.extract_landmarks(clip, engine=engine, sample_fps=5.0)
        assert [f.t_seconds for f in frames] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        assert strict.calls == [0, 200, 400, 600, 800, 1000]
        assert all(b > a for a, b in zip(strict.calls, strict.calls[1:]))


class TestDefaultEngine:
    def test_missing_asset_raises_with_variable_name(self, tmp_path, monkeypatch):
        settings = Settings(body_landmarker_model=str(tmp_path / "missing.task"))
        monkeypatch.setattr(body, "get_settings", lambda: settings)
        with pytest.raises(FileNotFoundError, match="BODY_LANDMARKER_MODEL"):
            body._default_engine()

    def test_uses_configured_model_path(self, tmp_path, monkeypatch):
        model_asset = tmp_path / "holistic_landmarker.task"
        model_asset.write_bytes(b"fake")
        settings = Settings(body_landmarker_model=str(model_asset))
        fake = FakeEngine(mm_result())
        seen: list[str] = []
        monkeypatch.setattr(body, "get_settings", lambda: settings)
        monkeypatch.setattr(body, "_build_engine", lambda path: seen.append(str(path)) or fake)
        assert body._default_engine() is fake
        assert seen == [str(model_asset)]
