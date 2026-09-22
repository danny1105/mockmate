"""Epic 2 / Story 7: the start-interview flow.

:func:`start_session` creates a fresh :class:`~mockmate.models.Session` for the
selected role, seeded with that role's ``question_ids`` from the
:class:`~mockmate.interview.questions.QuestionBank` (bank order preserved).

This module is session *creation* only. State-machine transitions
(start → in-progress → complete) and answer-boundary recording belong to
Story 9 and will extend this module.
"""

from __future__ import annotations

import uuid

from mockmate.interview.questions import QuestionBank
from mockmate.models import Session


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
    and status ``STARTED``: Story 9's state machine owns the transitions.
    """
    questions = bank.questions_for_role(role)
    if not questions:
        raise ValueError(f"no questions for role {role!r} in bank")
    return Session(
        session_id=session_id or f"s_{uuid.uuid4().hex}",
        role=role,
        question_ids=[q.id for q in questions],
    )
