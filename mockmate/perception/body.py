"""Epic 5 / Stories 22a–22b: MediaPipe landmark extraction from an answer's video.

Sampled at ~5 fps, never every frame, per AGENTS.md. This module is the only
place that imports mediapipe and cv2 (lazily); Stories 23–25 consume the
:class:`~mockmate.models.FrameLandmarks` structures through
:func:`load_landmarks`, never the libraries directly.

- :func:`extract_landmarks` — pure-ish file → ``list[FrameLandmarks]``, one
  entry per sampled frame. The engine is **injected** (duck-typed
  ``detect_for_video`` matching the Tasks-API ``HolisticLandmarker``), so
  tests run hermetic with a fake, never touching a model checkpoint.
- :func:`write_landmarks` / :func:`load_landmarks` — persist/read the sampled
  frames as JSONL (one frame per line), so raw landmarks never bloat the
  ``Session`` object and Stories 23–25 can re-derive signals cheaply (no
  MediaPipe re-run) when tuning their thresholds.
- :func:`analyze_landmarks` — the segment adapter: extracts ``meta.video_path``,
  caches it, and returns an updated copy carrying ``landmarks_path`` and a
  light :class:`~mockmate.models.BodyMetrics` (metadata only). Uses the
  configured Tasks-API engine (``Settings.body_landmarker_model``) and
  ``Settings.video_sample_fps`` by default, both injectable for tests.
- :func:`_default_engine` / :func:`_build_engine` — the cached process-wide
  ``HolisticLandmarker`` in VIDEO mode; swapping it touches only this module.

No scoring here — that is Story 27.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from mockmate.config import get_settings
from mockmate.models import AnswerMeta, BodyMetrics, FrameLandmarks, Landmark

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


def analyze_landmarks(
    meta: AnswerMeta,
    *,
    engine: object | None = None,
    sample_fps: float | None = None,
) -> AnswerMeta:
    """Extract + cache ``meta.video_path``'s landmarks; return ``meta`` with
    ``landmarks_path`` and a light ``body`` set.

    Does not mutate ``meta`` (frozen): the caller replaces the entry in
    ``session.answers`` with the returned copy. Existing ``voice`` fields are
    preserved (``body`` is a separate accumulator). ``engine`` defaults to the
    configured :func:`_default_engine`; ``sample_fps`` to
    ``Settings.video_sample_fps`` — both injectable so tests stay hermetic.
    Cache path derives from the video path: ``a_001.mp4`` →
    ``a_001.landmarks.jsonl``. The ``converted`` gate and idempotency are the
    pipeline's job, not this adapter's.
    """

    if sample_fps is None:
        sample_fps = float(get_settings().video_sample_fps)
    frames = extract_landmarks(
        meta.video_path,
        engine=_default_engine() if engine is None else engine,
        sample_fps=sample_fps,
    )
    path = _landmarks_path_for(meta.video_path)
    write_landmarks(frames, path)
    body = BodyMetrics(sample_fps=sample_fps, frame_count=len(frames))
    return meta.model_copy(update={"landmarks_path": str(path), "body": body})


def _landmarks_path_for(video_path: str | Path) -> Path:
    """The JSONL cache path for an answer's video: ``a_001.mp4`` → ``a_001.landmarks.jsonl``."""
    path = Path(video_path)
    return path.with_name(f"{path.stem}.landmarks.jsonl")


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


@lru_cache(maxsize=1)
def _build_engine(model_path: str | Path):
    """A Tasks-API ``HolisticLandmarker`` (VIDEO mode), cached per model path.

    Loading the model asset is expensive and wrong per-answer — cache it. The
    lazy import mirrors the faster-whisper/librosa pattern: mediapipe is only
    pulled when the real engine is actually built, never at import time.
    """

    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision as vision_module

    options = vision_module.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision_module.RunningMode.VIDEO,
    )
    return vision_module.HolisticLandmarker.create_from_options(options)


def _default_engine():
    """The engine for the configured ``Settings.body_landmarker_model``.

    Fails loudly when the asset is absent — the gitignored ``.task`` must be
    downloaded once, like a whisper checkpoint — naming the variable to set,
    never the caller. The error is about a missing file, not a credential.
    """

    settings = get_settings()
    path = Path(settings.body_landmarker_model)
    if not path.is_file():
        raise FileNotFoundError(
            f"body landmarker model not found: {path} — download holistic_landmarker.task "
            "and set BODY_LANDMARKER_MODEL in .env"
        )
    return _build_engine(settings.body_landmarker_model)
