"""Epic 2 / Story 10: the post-session summary, rolled up from a completed Session.

:func:`summarize` is a pure function over one :class:`~mockmate.models.Session`:
role, questions answered, and total duration — counts and timestamps only.
Scoring, competencies, and any perception/LLM analysis are Epics 4–7 and do
not belong here.

``questions_answered`` is ``len(question_ids)``: the state machine (Story 9)
only reaches ``COMPLETED`` by advancing through every question, and Next/Skip
are indistinguishable at this layer, so a completed session implies all
questions were traversed. Epic 3's per-answer segments (``session.answers``)
will replace this with a real per-answer count.
"""

from __future__ import annotations

from dataclasses import dataclass

from mockmate.models import Session, SessionStatus


@dataclass(frozen=True)
class SessionSummary:
    """Counts and duration of one completed interview — plain data, no scoring."""

    role: str
    questions_answered: int
    duration_seconds: float | None


def summarize(session: Session) -> SessionSummary:
    """Roll ``session`` up into a :class:`SessionSummary`.

    Precondition: ``session.status`` is ``COMPLETED`` — summarizing a session
    that has not finished is a mistake, so it raises ``ValueError`` rather
    than returning half-truths. ``duration_seconds`` is ``None`` if either
    timestamp is missing (defensive; the state machine stamps both).
    """
    if session.status is not SessionStatus.COMPLETED:
        raise ValueError(
            f"cannot summarize session in status {session.status.value!r}, expected 'completed'"
        )
    duration: float | None = None
    if session.started_at is not None and session.completed_at is not None:
        duration = (session.completed_at - session.started_at).total_seconds()
    return SessionSummary(
        role=session.role,
        questions_answered=len(session.question_ids),
        duration_seconds=duration,
    )


def format_duration(seconds: float) -> str:
    """Render ``seconds`` as ``M:SS`` (or ``H:MM:SS`` at ≥ 1 h); negatives clamp to 0."""
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
