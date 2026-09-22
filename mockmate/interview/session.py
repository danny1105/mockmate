"""Epic 2 / Story 7 + Story 9: session creation and the lifecycle state machine.

:func:`start_session` creates a fresh :class:`~mockmate.models.Session` for the
selected role, seeded with that role's ``question_ids`` from the
:class:`~mockmate.interview.questions.QuestionBank` (bank order preserved).

Story 9 adds the validated lifecycle — ``STARTED → IN_PROGRESS → COMPLETED``:

- :func:`begin_answer` — first answer starts the session (sets ``started_at``).
- :func:`advance_answer` — finishes the current answer: opens the next one
  (moving the logical boundary ``current_question_id``) or, past the last
  question, completes the session.
- :func:`complete_session` — the raw ``IN_PROGRESS → COMPLETED`` move (sets
  ``completed_at``, clears the boundary).

Every move is checked against ``_ALLOWED``; anything else raises
:class:`InvalidTransitionError` with the rejected ``from → to`` pair.
Boundaries here are *logical only* — which question is being answered.
Media segmentation and recording are Epic 3 and do not belong in this module.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from mockmate.interview.questions import QuestionBank
from mockmate.models import Session, SessionStatus


class InvalidTransitionError(ValueError):
    """A lifecycle move outside the allowed ``STARTED → IN_PROGRESS → COMPLETED`` table.

    Subclasses ``ValueError`` so existing broad handlers keep working.
    """


_ALLOWED: dict[SessionStatus, tuple[SessionStatus, ...]] = {
    SessionStatus.STARTED: (SessionStatus.IN_PROGRESS,),
    SessionStatus.IN_PROGRESS: (SessionStatus.COMPLETED,),
    SessionStatus.COMPLETED: (),
}


def start_session(
    role: str,
    bank: QuestionBank,
    *,
    session_id: str | None = None,
) -> Session:
    """Build a ``STARTED`` session for ``role`` with the bank's question ids.

    Question ids are seeded in the order the author wrote them
    (``QuestionBank.questions_for_role`` preserves bank order). An unknown role
    — zero questions in the bank — is always a mistake for this tool, so it
    fails fast, mirroring ``QuestionBank.load_from_dir``'s empty-bank guard.

    ``session_id`` defaults to ``s_<uuid4 hex>`` — a single path component,
    safe for ``mockmate.storage.session_dir``. ``started_at`` stays ``None``
    and status ``STARTED``: :func:`begin_answer` owns the first transition.
    """
    questions = bank.questions_for_role(role)
    if not questions:
        raise ValueError(f"no questions for role {role!r} in bank")
    return Session(
        session_id=session_id or f"s_{uuid.uuid4().hex}",
        role=role,
        question_ids=[q.id for q in questions],
    )


def _check_transition(session: Session, target: SessionStatus) -> None:
    """Reject any move not in ``_ALLOWED`` with the rejected pair in the message."""
    if target in _ALLOWED[session.status]:
        return
    if target is session.status:
        raise InvalidTransitionError(
            f"invalid session transition: session already {target.value}"
        )
    raise InvalidTransitionError(
        f"invalid session transition: {session.status.value} → {target.value}"
    )


def begin_answer(session: Session, *, now: datetime | None = None) -> None:
    """``STARTED → IN_PROGRESS``: open the first answer and stamp ``started_at``.

    Records the logical boundary (``current_question_id`` = first question).
    ``now`` defaults to ``datetime.now()``, injectable for deterministic tests.
    """
    if not session.question_ids:
        raise ValueError("session has no questions to answer")
    _check_transition(session, SessionStatus.IN_PROGRESS)
    session.status = SessionStatus.IN_PROGRESS
    session.started_at = now or datetime.now()
    session.current_question_id = session.question_ids[0]


def complete_session(session: Session, *, now: datetime | None = None) -> None:
    """``IN_PROGRESS → COMPLETED``: stamp ``completed_at``, clear the boundary."""
    _check_transition(session, SessionStatus.COMPLETED)
    session.status = SessionStatus.COMPLETED
    session.completed_at = now or datetime.now()
    session.current_question_id = None


def advance_answer(session: Session, *, now: datetime | None = None) -> None:
    """Finish the current answer: open the next one, or complete past the last.

    Requires ``IN_PROGRESS`` — a session must :func:`begin_answer` first and
    cannot advance once completed. Moves ``current_question_id`` to the next
    question id, or delegates to :func:`complete_session` on the last one.
    """
    if session.status is not SessionStatus.IN_PROGRESS:
        raise InvalidTransitionError(
            f"cannot advance answer: session status is {session.status.value!r}, "
            f"expected 'in_progress'"
        )
    if session.current_question_id not in session.question_ids:
        raise ValueError(
            f"current_question_id {session.current_question_id!r} "
            f"is not in this session's question_ids"
        )
    index = session.question_ids.index(session.current_question_id)
    if index == len(session.question_ids) - 1:
        complete_session(session, now=now)
    else:
        session.current_question_id = session.question_ids[index + 1]
