"""Epic 5 / Story 22a: MediaPipe landmark extraction from an answer's video.

Sampled at ~5 fps (``DEFAULT_SAMPLE_FPS``), never every frame, per AGENTS.md.
This module is the only place that imports mediapipe and cv2 (lazily); Stories
23–25 consume the :class:`~mockmate.models.FrameLandmarks` structures through
:func:`load_landmarks`, never the libraries directly. The segment adapter,
default-engine wiring, and pipeline stage ship in Story 22b.

- :func:`extract_landmarks` — pure-ish file → ``list[FrameLandmarks]``, one
  entry per sampled frame. The engine is **injected** (duck-typed
  ``detect_for_video`` matching the Tasks-API ``HolisticLandmarker``), so
  tests run hermetic with a fake, never touching a model checkpoint.
- :func:`write_landmarks` / :func:`load_landmarks` — persist/read the sampled
  frames as JSONL (one frame per line), so raw landmarks never bloat the
  ``Session`` object and Stories 23–25 can re-derive signals cheaply (no
  MediaPipe re-run) when tuning their thresholds.

No scoring here — that is Story 27.
"""

from __future__ import annotations

import json
from pathlib import Path

from mockmate.models import FrameLandmarks, Landmark

# Measurement default for frame resampling, matching ``Settings.video_sample_fps``.
# AGENTS.md: never process every frame. Not a scoring threshold.
DEFAULT_SAMPLE_FPS: float = 5.0


def extract_landmarks(
    video_path: str | Path,
    *,
    engine: object,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
) -> list[FrameLandmarks]:
    """Sample ``video_path`` and run the injected landmark ``engine`` per frame.

    Every ``round(fps / sample_fps)``-th frame is pushed to the engine (5 fps
    default); the rest are read and skipped, so decode stays cheap but
    inference only runs at the sampled rate. ``t_seconds`` and the monotonic
    ``timestamp_ms`` derive from the reader's fps (falling back to 1.0 when the
    container omits it, so a timestamp is always well-defined).

    ``engine`` exposes ``detect_for_video(image, timestamp_ms)`` returning a
    result with ``face_landmarks``, ``pose_landmarks``, ``left_hand_landmarks``,
    ``right_hand_landmarks`` — the Tasks-API ``HolisticLandmarker`` shape,
    or a duck-typed fake. Found-nothing detectors map to empty lists.

    Raises :class:`FileNotFoundError` when the segment file does not exist — a
    vanished source is a real data-loss bug, same stance as ``transcribe``.
    """

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"no video segment to analyze: {path}")

    import cv2
    from mediapipe import Image, ImageFormat

    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 1.0)
        step = max(1, round(fps / sample_fps))
        frames: list[FrameLandmarks] = []
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = engine.detect_for_video(
                    Image(image_format=ImageFormat.SRGB, data=rgb),
                    timestamp_ms=round(index * 1000 / fps),
                )
                frames.append(_to_frame(index / fps, result))
            index += 1
        return frames
    finally:
        cap.release()


def write_landmarks(frames: list[FrameLandmarks], path: str | Path) -> None:
    """Persist ``frames`` as JSONL at ``path`` — one line per sampled frame.

    Creates parent dirs as needed; each line is the frame's ``to_dict()``
    shape so :func:`load_landmarks` round-trips exactly. Raw landmarks never
    enter the ``Session`` JSON.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for frame in frames:
            fh.write(json.dumps(frame.to_dict()) + "\n")


def load_landmarks(path: str | Path) -> list[FrameLandmarks]:
    """Read a :func:`write_landmarks` cache back into ``list[FrameLandmarks]``.

    Consumption seam for Stories 23–25: read this file, never re-run MediaPipe.
    Raises :class:`FileNotFoundError` when absent — same data-loss stance.
    """

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no landmark cache to load: {path}")
    frames: list[FrameLandmarks] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            frames.append(FrameLandmarks.from_dict(json.loads(line)))
    return frames


def _to_frame(t_seconds: float, result: object) -> FrameLandmarks:
    """Map one engine result (Tasks-API shape or a duck-typed fake) to a frame."""
    return FrameLandmarks(
        t_seconds=round(t_seconds, 4),
        face=_as_landmarks(getattr(result, "face_landmarks", None)),
        pose=_as_landmarks(getattr(result, "pose_landmarks", None)),
        left_hand=_as_landmarks(getattr(result, "left_hand_landmarks", None)),
        right_hand=_as_landmarks(getattr(result, "right_hand_landmarks", None)),
    )


def _as_landmarks(mm_landmarks: object | None) -> list[Landmark]:
    """Map a MediaPipe-normalized landmark collection (or None) to Landmarks."""
    if not mm_landmarks:
        return []
    return [
        Landmark(
            x=float(lm.x),
            y=float(lm.y),
            z=float(lm.z),
            visibility=_ratio(getattr(lm, "visibility", None)),
        )
        for lm in mm_landmarks
    ]


def _ratio(value: object | None) -> float | None:
    """Coerce a visibility probability, tolerating ``None`` from fakes."""
    return None if value is None else float(value)
