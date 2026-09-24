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
- :func:`measure_eye_contact` — pure Story 23 estimator: classifies each cached
  frame's head orientation as looking at the camera (horizontal + vertical
  face-mesh proxies) and aggregates to an eye_contact_percent.
- :func:`analyze_eye_contact` — the Story 23 adapter: reads ``meta.landmarks_path``
  via :func:`load_landmarks` (never a MediaPipe re-run) and returns an updated
  copy with ``body.eye_contact`` set, preserving existing fields.
- :func:`measure_posture` — pure Story 24 estimator: the hip→shoulder spine axis
  vs the image vertical, one trunk-lean angle per cached frame, full per-frame
  list + mean only — no band, no "upright" judgment.
- :func:`analyze_posture` — the Story 24 adapter: reads ``meta.landmarks_path``
  via :func:`load_landmarks` (never a MediaPipe re-run) and returns an updated
  copy with ``body.posture`` set, preserving existing fields.
- :func:`measure_gesture` — pure Story 25a estimator: per-transition wrist
  displacement per hand from the cached hand landmarks, pooled into mean +
  population variance — no band, no "too fidgety" judgment.
- :func:`analyze_gesture` — the Story 25b adapter: reads ``meta.landmarks_path``
  via :func:`load_landmarks` (never a MediaPipe re-run) and returns an updated
  copy with ``body.gesture`` set, preserving existing fields.
- :class:`_MonotonicEngine` — the cached process-wide engine in VIDEO mode: a
  duck-typed ``detect_for_video`` adapter wrapping the ``HolisticLandmarker``
  and owning the strictly-increasing ``timestamp_ms`` floor VIDEO mode demands
  across answers (see the class docstring). :func:`_default_engine` /
  :func:`_build_engine` construct and cache it; swapping the model touches
  only this module.

No scoring here — that is Story 27 (the rubric's ``eye_contact_target``,
``posture_angle_ok`` and ``fidget_variance_max``).
"""

from __future__ import annotations

import json
import statistics
from functools import lru_cache
from math import atan2, degrees, dist
from pathlib import Path

from mockmate.config import get_settings
from mockmate.models import (
    AnswerMeta,
    BodyMetrics,
    EyeContactMetrics,
    FrameLandmarks,
    GestureMetrics,
    Landmark,
    PostureMetrics,
)

# Measurement default for frame resampling, matching ``Settings.video_sample_fps``.
# AGENTS.md: never process every frame. Not a scoring threshold.
DEFAULT_SAMPLE_FPS: float = 5.0

# Face-mesh indices the eye-contact estimator reads (Story 23). Stable across
# MediaPipe's 468- and 478-point face meshes: nose tip + the two eye corners.
_FACE_NOSE_TIP: int = 1
_FACE_EYE_LEFT_OUTER: int = 33
_FACE_EYE_RIGHT_OUTER: int = 263

# Eye-to-eye width below which the normalized offsets are unstable: unmeasurable.
_MIN_EYE_WIDTH: float = 1e-4

# Story 23 head-orientation estimate: *measurement* definitions (like
# ``DEFAULT_MIN_PAUSE_SECONDS``), never scoring thresholds (that is Story 27 via
# the rubric's ``eye_contact_target``). Each is normalized by eye-to-eye width
# (scale-invariant); looking at the camera requires BOTH axes in tolerance:
# - horizontal: the nose drifts at most ``DEFAULT_MAX_NOSE_OFFSET_X`` eye widths
#   off the eye-midpoint (catches turning left/right).
# - vertical: the nose sits at most ``DEFAULT_MAX_NOSE_DROP_Y`` eye widths below
#   the eye line — one-sided, catching the dominant failure of pitching down at
#   notes. Up at the ceiling is rare, and a lower bound is where per-face
#   geometry varies most — verify on fixture clips.
DEFAULT_MAX_NOSE_OFFSET_X: float = 0.1
DEFAULT_MAX_NOSE_DROP_Y: float = 1.0

# Pose-landmark indices the posture estimator reads (Story 24): the shoulder
# and hip pairs. Stable in MediaPipe Pose's 33-point skeleton.
_POSE_LEFT_SHOULDER: int = 11
_POSE_RIGHT_SHOULDER: int = 12
_POSE_LEFT_HIP: int = 23
_POSE_RIGHT_HIP: int = 24

# Hand-landmark anchor the gesture estimator tracks (Story 25): the wrist,
# index 0 of MediaPipe's 21-point hand skeleton — the most stably detected
# landmark whenever a hand is present. A geometry choice, not a threshold.
_HAND_WRIST: int = 0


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
    container omits it, so a timestamp is always well-defined). Because the
    cached process-wide engine is reused across answers and each answer's
    counter restarts at 0, the production engine guards strict monotonicity for
    its whole lifetime (see :class:`_MonotonicEngine`); injected fakes are the
    test's own contract.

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


def measure_eye_contact(
    frames: list[FrameLandmarks],
    *,
    max_nose_offset_x: float = DEFAULT_MAX_NOSE_OFFSET_X,
    max_nose_drop_y: float = DEFAULT_MAX_NOSE_DROP_Y,
) -> EyeContactMetrics:
    """Classify each sampled frame's head orientation (Story 23, pure).

    A frame is *measurable* only when its face mesh carries the nose tip and
    both eye outer corners with a non-degenerate eye-to-eye width; any other
    frame (no face, partial, tiny) is excluded from the denominator — nothing to
    measure, not a judgment. Looking at the camera requires both axes in
    tolerance, each normalized by eye width:

    - ``abs(nose.x - eye_mid.x) / width <= max_nose_offset_x`` — not turned.
    - ``(nose.y - eye_mid.y) / width <= max_nose_drop_y`` — not pitched down
      at notes/keyboard; one-sided (upward pitch is not flagged).

    ``eye_contact_percent`` is ``looked / measurable * 100`` rounded to one
    decimal, ``None`` when nothing was measurable; ``looked_frames`` /
    ``measurable_frames`` are the supporting counts Story 27 cites as evidence.
    Head-orientation proxy for gaze, not true iris gaze — measuring only, no
    idea whether the percentage is "good" (that is Story 27's rubric scoring).
    """

    measurable = 0
    looked = 0
    for frame in frames:
        looking = _eye_contact_frame(frame, max_nose_offset_x, max_nose_drop_y)
        if looking is None:
            continue
        measurable += 1
        if looking:
            looked += 1
    percent = round(looked * 100.0 / measurable, 1) if measurable else None
    return EyeContactMetrics(
        eye_contact_percent=percent,
        looked_frames=looked,
        measurable_frames=measurable,
    )


def analyze_eye_contact(
    meta: AnswerMeta,
    *,
    max_nose_offset_x: float = DEFAULT_MAX_NOSE_OFFSET_X,
    max_nose_drop_y: float = DEFAULT_MAX_NOSE_DROP_Y,
) -> AnswerMeta:
    """Read ``meta.landmarks_path`` and aggregate eye contact onto ``body``.

    The Story 23 consumption seam, mirroring the Epic 4 adapters: reads the
    cached landmarks through :func:`load_landmarks` — never a MediaPipe re-run —
    measures, and returns ``meta`` with ``body.eye_contact`` set. ``meta`` is
    frozen: the caller replaces the entry in ``session.answers`` with the
    returned copy; existing ``body`` metadata and voice/transcript fields are
    preserved. Raises :class:`ValueError` when the answer has no landmark cache
    and :class:`FileNotFoundError` when the cache file is missing (data loss,
    same stance as ``load_landmarks``).
    """

    if meta.landmarks_path is None:
        raise ValueError(
            "cannot analyze eye contact: answer has no landmarks; run analyze_landmarks first"
        )
    metrics = measure_eye_contact(
        load_landmarks(meta.landmarks_path),
        max_nose_offset_x=max_nose_offset_x,
        max_nose_drop_y=max_nose_drop_y,
    )
    body = (meta.body or BodyMetrics()).model_copy(update={"eye_contact": metrics})
    return meta.model_copy(update={"body": body})


def measure_posture(frames: list[FrameLandmarks]) -> PostureMetrics:
    """Torso-lean angle per sampled frame, aggregated (Story 24, pure).

    Pure geometry, no judgment: for each frame with a usable pose (both
    shoulders and both hips present) the trunk-lean angle is the angle between
    the hip→shoulder spine axis and the image vertical —
    ``degrees(atan2(|dx|, |dy|))`` — always in [0, 90], symmetric left/right
    (the rubric's ``posture_angle_ok = 15`` is "each side of upright"). Scale- and
    distance-invariant by construction, so no normalizing constant is needed.
    Frames without a usable pose are excluded from ``measurable_frames`` —
    nothing to measure, not a judgment.

    Raw angles only: ``spine_angles_deg`` keeps every measurable frame's full-
    precision lean, and ``mean_angle_deg`` rounds the mean to one decimal
    (``None`` when nothing was measurable). No band, no "% upright" — Story 27
    reads the rubric's ``posture_angle_ok`` and counts/derives the score from
    ``spine_angles_deg``. Like the eye-contact estimator, this uses 2D
    landmarks, so forward slouch and back slouch look identical in the image
    plane (a collapsed-posture blind spot; MediaPipe's rough ``z`` is out of
    scope here and the frame is measured by its sideways lean only).
    """

    angles: list[float] = []
    for frame in frames:
        angle = _posture_frame(frame)
        if angle is None:
            continue
        angles.append(angle)
    mean = round(sum(angles) / len(angles), 1) if angles else None
    return PostureMetrics(
        spine_angles_deg=angles,
        mean_angle_deg=mean,
        measurable_frames=len(angles),
    )


def analyze_posture(meta: AnswerMeta) -> AnswerMeta:
    """Read ``meta.landmarks_path`` and aggregate posture onto ``body``.

    The Story 24 consumption seam, mirroring :func:`analyze_eye_contact`: reads
    the cached landmarks through :func:`load_landmarks` — never a MediaPipe
    re-run — measures, and returns ``meta`` with ``body.posture`` set. ``meta``
    is frozen: the caller replaces the entry in ``session.answers`` with the
    returned copy; existing ``body`` metadata and the Story 23 ``eye_contact``,
    voice, and transcript fields are preserved. Raises :class:`ValueError` when
    the answer has no landmark cache and :class:`FileNotFoundError` when the
    cache file is missing (data loss, same stance as ``load_landmarks``).
    """

    if meta.landmarks_path is None:
        raise ValueError(
            "cannot analyze posture: answer has no landmarks; run analyze_landmarks first"
        )
    metrics = measure_posture(load_landmarks(meta.landmarks_path))
    body = (meta.body or BodyMetrics()).model_copy(update={"posture": metrics})
    return meta.model_copy(update={"body": body})


def measure_gesture(frames: list[FrameLandmarks]) -> GestureMetrics:
    """Per-transition hand movement, aggregated per answer (Story 25, pure).

    Pure geometry, no judgment: each measured observation is one hand's wrist
    displacement between two consecutive sampled frames where that hand was
    present in both (``dist`` of normalized x/y — scale-invariant). A
    present-but-still hand contributes a real ``0.0`` (stillness is meaningful
    data); a hand present in only one frame of a pair is skipped — nothing to
    measure, not a judgment.

    Left and right hands pool into one observation set (both hands interleaved
    over the frame pairs), so ``mean_movement`` and ``movement_variance`` are
    single answer-level numbers even when only one hand tracks or the other
    flickers. ``movement_variance`` is the *population* variance over the
    pooled transitions (denominator ``n`` — the observed answer's whole
    distribution, well-defined even for one observation) rounded to six decimals.
    Descriptive statistics only: no band, no "too fidgety" judgment — Story 27
    reads ``movement_variance`` against the rubric's ``fidget_variance_max``.
    The wrist anchor under-counts finger-only fidgets with a still wrist; verify
    against a still-wrist fixture when calibrating Story 27.
    """

    left: list[float] = []
    right: list[float] = []
    pooled: list[float] = []
    transitions = 0
    for prev, cur in zip(frames, frames[1:]):
        measured_any = False
        if prev.left_hand and cur.left_hand:
            displacement = _wrist_displacement(prev.left_hand, cur.left_hand)
            left.append(displacement)
            pooled.append(displacement)
            measured_any = True
        if prev.right_hand and cur.right_hand:
            displacement = _wrist_displacement(prev.right_hand, cur.right_hand)
            right.append(displacement)
            pooled.append(displacement)
            measured_any = True
        if measured_any:
            transitions += 1
    mean = round(sum(pooled) / len(pooled), 1) if pooled else None
    variance = round(statistics.pvariance(pooled), 6) if pooled else None
    return GestureMetrics(
        left_movements=left,
        right_movements=right,
        mean_movement=mean,
        movement_variance=variance,
        measurable_transitions=transitions,
    )


def analyze_gesture(meta: AnswerMeta) -> AnswerMeta:
    """Read ``meta.landmarks_path`` and aggregate gesture onto ``body``.

    The Story 25 consumption seam, mirroring :func:`analyze_posture`: reads the
    cached landmarks through :func:`load_landmarks` — never a MediaPipe re-run —
    measures, and returns ``meta`` with ``body.gesture`` set. ``meta`` is
    frozen: the caller replaces the entry in ``session.answers`` with the
    returned copy; existing ``body`` metadata and the Story 23 ``eye_contact`` /
    Story 24 ``posture``, voice, and transcript fields are preserved. Raises
    :class:`ValueError` when the answer has no landmark cache and
    :class:`FileNotFoundError` when the cache file is missing (data loss, same
    stance as ``load_landmarks``).
    """

    if meta.landmarks_path is None:
        raise ValueError(
            "cannot analyze gesture: answer has no landmarks; run analyze_landmarks first"
        )
    metrics = measure_gesture(load_landmarks(meta.landmarks_path))
    body = (meta.body or BodyMetrics()).model_copy(update={"gesture": metrics})
    return meta.model_copy(update={"body": body})


def _wrist_displacement(hand_a: list[Landmark], hand_b: list[Landmark]) -> float:
    """Euclidean distance between two hands' wrist positions (normalized units).

    Callers guarantee both hands are present (non-empty lists); the wrist is
    ``_HAND_WRIST`` (index 0) of MediaPipe's 21-landmark hand skeleton.
    """

    a = hand_a[_HAND_WRIST]
    b = hand_b[_HAND_WRIST]
    return dist((a.x, a.y), (b.x, b.y))


def _eye_contact_frame(
    frame: FrameLandmarks,
    max_nose_offset_x: float,
    max_nose_drop_y: float,
) -> bool | None:
    """Per-frame looking-at-camera test; ``None`` marks the frame unmeasurable."""
    if len(frame.face) <= _FACE_EYE_RIGHT_OUTER:
        return None
    nose = frame.face[_FACE_NOSE_TIP]
    left_eye = frame.face[_FACE_EYE_LEFT_OUTER]
    right_eye = frame.face[_FACE_EYE_RIGHT_OUTER]
    width = abs(right_eye.x - left_eye.x)
    if width < _MIN_EYE_WIDTH:
        return None
    mid_x = (left_eye.x + right_eye.x) / 2.0
    mid_y = (left_eye.y + right_eye.y) / 2.0
    offset_x = abs(nose.x - mid_x) / width
    drop_y = (nose.y - mid_y) / width
    return offset_x <= max_nose_offset_x and drop_y <= max_nose_drop_y


def _posture_frame(frame: FrameLandmarks) -> float | None:
    """Per-frame trunk-lean angle from upright; ``None`` marks it unmeasurable.

    Requires both shoulders and both hips (pose index 24 present). The lean is
    the angle between the hip→shoulder spine axis and the image vertical; exact
    side is dropped (|dx|) so a left or right lean of the same size reads the
    same, matching "degrees each side of upright". A horizontal torso (dy≈0)
    is a tall angle, approaching 90°; a degenerate shoulder==hip midpoint
    (dx=dy=0) would measure as 0° — physically impossible, and only reachable
    with two identical landmark slots, so no guard is worth a constant.
    """

    if len(frame.pose) <= _POSE_RIGHT_HIP:
        return None
    s_l = frame.pose[_POSE_LEFT_SHOULDER]
    s_r = frame.pose[_POSE_RIGHT_SHOULDER]
    h_l = frame.pose[_POSE_LEFT_HIP]
    h_r = frame.pose[_POSE_RIGHT_HIP]
    s_mid_x = (s_l.x + s_r.x) / 2.0
    s_mid_y = (s_l.y + s_r.y) / 2.0
    h_mid_x = (h_l.x + h_r.x) / 2.0
    h_mid_y = (h_l.y + h_r.y) / 2.0
    return degrees(atan2(abs(h_mid_x - s_mid_x), abs(h_mid_y - s_mid_y)))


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


class _MonotonicEngine:
    """Duck-typed ``detect_for_video`` enforcing VIDEO mode's strictly-increasing timestamps.

    ``HolisticLandmarker`` in ``RunningMode.VIDEO`` remembers the last
    ``timestamp_ms`` it handled and raises ``ValueError: Input timestamp must
    be monotonically increasing`` on any later, equal, or earlier value.
    :func:`_build_engine` caches ONE engine process-wide, and every answer's
    extraction restarts its own counter at 0, so the second answer feeds the
    shared engine a timestamp no larger than the first answer's last one — a
    crash only real multi-answer interviews hit.

    The wrapper owns the engine's monotonic floor and never lets it go
    backward: the caller's candidate passes through while it advances, and a
    regressing candidate (a new answer or a degenerate container) is bumped to
    ``floor + 1``. Full surface is ``detect_for_video`` — the only method every
    caller (and the fakes) needs — so nothing else is exposed.
    """

    def __init__(self, engine: object) -> None:
        self._engine = engine
        self._floor: int | None = None

    def detect_for_video(self, image, timestamp_ms: int) -> object:
        if self._floor is None or timestamp_ms > self._floor:
            self._floor = timestamp_ms
        else:
            self._floor += 1
        return self._engine.detect_for_video(image, timestamp_ms=self._floor)


@lru_cache(maxsize=1)
def _build_engine(model_path: str | Path):
    """The cached process-wide VIDEO-mode landmark engine for ``model_path``.

    Loading the model asset is expensive and wrong per-answer — cache it. The
    VIDEO-mode graph also demands strictly-increasing ``timestamp_ms`` across
    its whole lifetime, so the cached object is a :class:`_MonotonicEngine`
    wrapper: one instance owns both the underlying ``HolisticLandmarker`` and
    the monotonic floor (a separate answer would otherwise reset the counter
    and crash). The lazy import mirrors the faster-whisper/librosa pattern:
    mediapipe is only pulled when the real engine is actually built, never at
    import time.
    """

    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision as vision_module

    options = vision_module.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision_module.RunningMode.VIDEO,
    )
    landmarker = vision_module.HolisticLandmarker.create_from_options(options)
    return _MonotonicEngine(landmarker)


def _default_engine():
    """The monotonic-guarded engine for the configured ``Settings.body_landmarker_model``.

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
