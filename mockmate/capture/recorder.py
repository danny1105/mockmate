"""Epic 3 / Story 12: per-answer webcam recording anchored on answer boundaries.

The candidate records each answer with the webcam's native record button; the
app turns the webcam's ``start_recording`` / ``stop_recording`` events into
boundary-anchored clips on the session. These functions are the recording side
of the state-machine wiring — ``begin_answer`` / ``advance_answer`` (in
``mockmate.interview.session``) stay media-free by contract, so this module
keys off ``session.current_question_id`` instead.

Pure by invocation: every call takes the :class:`~mockmate.models.Session` and
an injectable ``clock`` (defaults to ``time.monotonic``), so the lifecycle is
unit-testable without a browser, Gradio, or cameras.

Story 12 deliberately does NOT normalize formats, write to disk, or build
``AnswerMeta`` segments — ``capture/convert.py`` (Story 13) consumes the raw
clips and persists per-answer segments.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable

from mockmate.models import RawClip, Session, SessionStatus


class RecordingError(ValueError):
    """A recording move outside the active-recording invariant.

    Subclasses ``ValueError`` so existing broad handlers keep working,
    mirroring ``mockmate.interview.session.InvalidTransitionError``.
    """


Clock = Callable[[], float]


def begin_recording(session: Session, *, clock: Clock = time.monotonic) -> None:
    """Open the recording for the current answer boundary.

    Anchors on ``session.current_question_id`` — the logical boundary set by
    ``begin_answer`` / ``advance_answer``. Requires ``IN_PROGRESS`` and a set
    boundary; rejects a second start while one is active. ``clock`` stamps the
    start time used by :func:`end_recording` to close the clip.
    """
    if session.status is not SessionStatus.IN_PROGRESS:
        raise RecordingError(
            f"cannot begin recording: session status is {session.status.value!r}, "
            f"expected 'in_progress'"
        )
    if session.current_question_id is None:
        raise RecordingError("cannot begin recording: no current answer boundary")
    if session.recording_question_id is not None:
        raise RecordingError(
            f"recording already active for question {session.recording_question_id!r}"
        )
    session.recording_question_id = session.current_question_id
    session.recording_started_ts = clock()


def end_recording(
    session: Session,
    video_path: str,
    *,
    clock: Clock = time.monotonic,
) -> RawClip:
    """Close the active recording into a :class:`RawClip` on the session.

    Requires an active recording and a non-empty raw clip path. Upserts by
    question: re-recording a question replaces its previous clip, so each
    answered question holds at most one (the latest take). Clears the active
    recording state but does NOT advance the boundary — ``advance_answer`` owns
    that, so a re-take is always possible until it runs.
    """
    if session.recording_question_id is None or session.recording_started_ts is None:
        raise RecordingError("no active recording to stop")
    if not video_path:
        raise RecordingError("cannot end recording: no clip path captured")
    clip = RawClip(
        answer_id=f"a_{uuid.uuid4().hex}",
        question_id=session.recording_question_id,
        start_ts=session.recording_started_ts,
        end_ts=clock(),
        video_path=video_path,
    )
    for i, existing in enumerate(session.raw_clips):
        if existing.question_id == clip.question_id:
            session.raw_clips[i] = clip
            break
    else:
        session.raw_clips.append(clip)
    session.recording_question_id = None
    session.recording_started_ts = None
    return clip


def current_question_clip(session: Session) -> RawClip | None:
    """The raw clip anchored to the current boundary, or ``None`` if unanswered.

    Drives the Next gate: the app must not advance past an answer with no
    recorded clip (the Skip path deliberately bypasses this).
    """
    if session.current_question_id is None:
        return None
    return next(
        (clip for clip in session.raw_clips if clip.question_id == session.current_question_id),
        None,
    )
