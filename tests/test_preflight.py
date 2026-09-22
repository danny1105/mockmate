"""Epic 3 / Story 11: camera/mic pre-flight device-check tests.

The checks are stateless clip verifiers, so everything runs against synthetic
fixtures written to ``tmp_path`` — a generated WAV for the mic, a cv2-written
clip for the camera — plus the UI gate (``render_preflight``) and the
not-yet-recorded paths. No browser or real hardware involved.
"""

from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from mockmate.capture.preflight import (
    MIN_AUDIO_SECONDS,
    MIN_VIDEO_SECONDS,
    DeviceCheck,
    DeviceState,
    check_audio_path,
    check_video,
)
from mockmate.ui.interview_panel import (
    DEVICES_PENDING,
    DEVICES_READY,
    InterviewUIState,
    render_preflight,
)


def write_wav(
    path: Path,
    sr: int = 16000,
    seconds: float = 2.0,
    amplitude: float = 0.3,
    channels: int = 1,
) -> Path:
    t = np.arange(int(sr * seconds)) / sr
    tone = amplitude * np.sin(2 * np.pi * 440 * t)
    if channels > 1:
        samples = np.stack([tone] * channels, axis=1).astype(np.float32)
    else:
        samples = tone.astype(np.float32)
    sf.write(str(path), samples, sr)
    return path


def write_clip(path: Path, seconds: float = 1.0, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 64))
    for _ in range(int(fps * seconds)):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    return path


class TestCheckAudio:
    def test_none_is_unchecked(self):
        check = check_audio_path(None)
        assert check.state is DeviceState.UNCHECKED

    def test_missing_path_is_unchecked(self, tmp_path: Path):
        check = check_audio_path(tmp_path / "nope.wav")
        assert check.state is DeviceState.UNCHECKED

    def test_unreadable_file_fails(self, tmp_path: Path):
        bad = tmp_path / "bad.wav"
        bad.write_bytes(b"this is not a wav file")
        check = check_audio_path(bad)
        assert check.state is DeviceState.FAILED

    def test_empty_file_fails(self, tmp_path: Path):
        empty = tmp_path / "empty.wav"
        empty.write_bytes(b"\x00" * 32)
        check = check_audio_path(empty)
        assert check.state is DeviceState.FAILED

    def test_silence_fails(self, tmp_path: Path):
        path = write_wav(tmp_path / "silence.wav", amplitude=0.0)
        check = check_audio_path(path)
        assert check.state is DeviceState.FAILED
        assert "silent" in check.message

    def test_short_clip_fails(self, tmp_path: Path):
        path = write_wav(tmp_path / "short.wav", seconds=MIN_AUDIO_SECONDS - 0.5)
        check = check_audio_path(path)
        assert check.state is DeviceState.FAILED
        assert "too short" in check.message

    def test_good_mono_clip_ok(self, tmp_path: Path):
        path = write_wav(tmp_path / "mic.wav")
        check = check_audio_path(path)
        assert check.state is DeviceState.OK
        assert "RMS" in check.message

    def test_good_stereo_int16_clip_ok(self, tmp_path: Path):
        t = np.arange(16000 * 2) / 16000
        tone = 0.3 * np.sin(2 * np.pi * 440 * t)
        samples = np.stack([tone, tone], axis=1)
        samples = (samples * np.iinfo(np.int16).max).astype(np.int16)
        path = tmp_path / "stereo.wav"
        sf.write(str(path), samples, 16000)
        check = check_audio_path(path)
        assert check.state is DeviceState.OK


class TestCheckVideo:
    def test_none_is_unchecked(self):
        check = check_video(None)
        assert check.state is DeviceState.UNCHECKED

    def test_missing_path_is_unchecked(self, tmp_path: Path):
        check = check_video(tmp_path / "nope.avi")
        assert check.state is DeviceState.UNCHECKED

    def test_unreadable_file_fails(self, tmp_path: Path):
        bad = tmp_path / "bad.avi"
        bad.write_bytes(b"definitely not a video")
        check = check_video(bad)
        assert check.state is DeviceState.FAILED

    def test_short_clip_fails(self, tmp_path: Path):
        path = write_clip(tmp_path / "short.avi", seconds=MIN_VIDEO_SECONDS / 2, fps=10.0)
        check = check_video(path)
        assert check.state is DeviceState.FAILED
        assert "too short" in check.message

    def test_good_clip_ok(self, tmp_path: Path):
        path = write_clip(tmp_path / "cam.avi", seconds=1.0, fps=10.0)
        check = check_video(path)
        assert check.state is DeviceState.OK
        assert "feed" in check.message


class TestRenderPreflight:
    def test_default_gates_start(self):
        state = InterviewUIState()
        view = render_preflight(state)
        assert view.can_start is False
        assert view.readiness == DEVICES_PENDING
        assert "Camera" in view.camera_status
        assert "Mic" in view.mic_status

    def test_camera_alone_is_not_ready(self):
        state = InterviewUIState()
        state.camera_check = DeviceCheck(DeviceState.OK, "working — 1.2s feed")
        view = render_preflight(state)
        assert view.can_start is False
        assert view.readiness == DEVICES_PENDING

    def test_both_ok_enables_start(self):
        state = InterviewUIState()
        state.camera_check = DeviceCheck(DeviceState.OK, "working — 1.2s feed")
        state.mic_check = DeviceCheck(DeviceState.OK, "working — 2.0s, RMS 0.30")
        view = render_preflight(state)
        assert view.can_start is True
        assert view.readiness == DEVICES_READY
