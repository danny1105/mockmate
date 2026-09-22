"""Epic 3 / Story 11: camera/mic pre-flight device checks.

Before an interview runs, the candidate's camera and microphone must be
permissioned *and* working. Browsers only grant permission on a real capture
attempt, and Gradio's capture components (``gr.Video`` webcam,
``gr.Audio`` microphone) are what trigger that prompt — so the server's side of
pre-flight is simply *verifying the clip* a component hands over.

This module is that verification, as stateless input → output checks:

- :func:`check_video` — a recorded clip has decodable frames and some duration.
- :func:`check_audio_path` — a recorded clip has signal above silence for long
  enough.

No recorders, no segmentation, no storage writes — Stories 12/13 own those.

The ``MIN_*`` / ``SILENCE_RMS`` constants are **device sanity bounds** — does
the hardware work — not scoring thresholds, so they never belong in
``docs/rubric.md`` (they are the same category as the story-level UI constants
in ``mockmate.ui.interview_panel``, not rubric targets).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

MIN_AUDIO_SECONDS = 1.0
MIN_VIDEO_SECONDS = 0.5
SILENCE_RMS = 0.005  # ~0.5% of full scale; below this the mic picked up nothing


class DeviceState(str, Enum):
    """Lifecycle of one device check."""

    UNCHECKED = "unchecked"
    OK = "ok"
    FAILED = "failed"


@dataclass(frozen=True)
class DeviceCheck:
    """Result of checking one device clip: state plus the evidence message."""

    state: DeviceState
    message: str


def _unchecked(reason: str) -> DeviceCheck:
    return DeviceCheck(DeviceState.UNCHECKED, f"not checked — {reason}")


def check_video(path: str | Path | None) -> DeviceCheck:
    """Verify a recorded clip decodes and has enough frames/duration.

    ``None`` or a nonexistent path is ``UNCHECKED`` (nothing to evaluate yet).
    An unreadable container, zero frames, or an under-length clip is ``FAILED``;
    otherwise ``OK`` with the measured duration in the message.
    """
    if not path or not Path(path).exists():
        return _unchecked("record a short clip to test the camera")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return DeviceCheck(DeviceState.FAILED, "could not read the clip")
    frames = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        frames += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if frames == 0 or not fps or fps <= 0:
        return DeviceCheck(DeviceState.FAILED, "no usable frames in the clip")
    duration = frames / fps
    if duration + 1e-9 < MIN_VIDEO_SECONDS:
        return DeviceCheck(
            DeviceState.FAILED,
            f"clip too short ({duration:.1f}s) — record at least {MIN_VIDEO_SECONDS:.1f}s",
        )
    return DeviceCheck(DeviceState.OK, f"working — {duration:.1f}s feed")


def check_audio_path(path: str | Path | None) -> DeviceCheck:
    """Verify a recorded clip has real signal and enough duration.

    Reads the clip with soundfile (the UI hands over a ``.wav`` file). Validates
    length and RMS, normalizing integer sample dtypes to ``[-1, 1]`` first so
    ``SILENCE_RMS`` is comparable across hardware.
    """
    if not path or not Path(path).exists():
        return _unchecked("record a short clip to test the mic")
    try:
        samples, sr = sf.read(str(path))
    except Exception:
        return DeviceCheck(DeviceState.FAILED, "could not read the clip")
    if sr is None or sr <= 0:
        return DeviceCheck(DeviceState.FAILED, "invalid sample rate in the clip")
    arr = np.asarray(samples)
    if arr.size == 0:
        return DeviceCheck(DeviceState.FAILED, "empty clip — nothing recorded")
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float64) / np.iinfo(arr.dtype).max
    else:
        arr = arr.astype(np.float64)
    duration = arr.shape[0] / sr
    rms = float(np.sqrt(np.mean(arr**2)))
    if duration + 1e-9 < MIN_AUDIO_SECONDS:
        return DeviceCheck(
            DeviceState.FAILED,
            f"clip too short ({duration:.1f}s) — record at least {MIN_AUDIO_SECONDS:.1f}s",
        )
    if rms <= SILENCE_RMS:
        return DeviceCheck(
            DeviceState.FAILED,
            f"no signal — clip is silent (RMS {rms:.3f}); the mic may be muted or blocked",
        )
    return DeviceCheck(DeviceState.OK, f"working — {duration:.1f}s, RMS {rms:.2f}")
