"""Epic 2 / Story 10: the post-session summary, rolled up from a completed Session.

:func:`summarize` is a pure function over one :class:`~mockmate.models.Session`:
role, questions answered, total duration, and per-answer segment durations —
counts and timestamps only. Scoring, competencies, and any perception/LLM
analysis are Epics 4–7 and do not belong here.

``questions_answered`` is ``len(session.answers)`` — the real per-answer count
Epic 3 / Story 14a surfaces. The state machine (Story 9) reaches ``COMPLETED``
by advancing through every question, but Skip can advance with no recorded
clip, so only segmented answers (:class:`~mockmate.models.AnswerMeta` entries)
count as answered. Per-answer durations come from each segment's own timestamp
span, so skipped questions are simply absent. Playback of these segments is
Story 14b's job in ``mockmate.ui.results_panel``.
"""

from __future__ import annotations

from dataclasses import dataclass

from mockmate.models import Session, SessionStatus


@dataclass(frozen=True)
class SegmentTiming:
    """One recorded answer's length — the summary's per-answer row."""

    question_id: str
    duration_seconds: float


@dataclass(frozen=True)
class SessionSummary:
    """Counts and duration of one completed interview — plain data, no scoring."""

    role: str
    questions_answered: int
    duration_seconds: float | None
    segments: tuple[SegmentTiming, ...] = ()


def summarize(session: Session) -> SessionSummary:
    """Roll ``session`` up into a :class:`SessionSummary`.

    Precondition: ``session.status`` is ``COMPLETED`` — summarizing a session
    that has not finished is a mistake, so it raises ``ValueError`` rather
    than returning half-truths. ``duration_seconds`` is ``None`` if either
    timestamp is missing (defensive; the state machine stamps both). Segments
    are listed in answer order, one per ``session.answers`` entry.
    """
    if session.status is not SessionStatus.COMPLETED:
        raise ValueError(
            f"cannot summarize session in status {session.status.value!r}, expected 'completed'"
        )
    duration: float | None = None
    if session.started_at is not None and session.completed_at is not None:
        duration = (session.completed_at - session.started_at).total_seconds()
    segments = tuple(
        SegmentTiming(
            question_id=meta.question_id,
            duration_seconds=meta.end_ts - meta.start_ts,
        )
        for meta in session.answers
    )
    return SessionSummary(
        role=session.role,
        questions_answered=len(session.answers),
        duration_seconds=duration,
        segments=segments,
    )


def format_duration(seconds: float) -> str:
    """Render ``seconds`` as ``M:SS`` (or ``H:MM:SS`` at ≥ 1 h); negatives clamp to 0."""
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
