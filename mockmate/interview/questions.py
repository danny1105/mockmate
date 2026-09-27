"""Epic 2 / Story 6: question bank loader.

Reads ``data/questions/*.json`` into :class:`~mockmate.models.Question` models and
validates the whole bank — well-formed files, valid question entries, unique ids.
An empty bank is always a mistake for this tool, so ``load_from_dir`` fails fast.

Exposes deterministic lookup by role: the seam Story 7's role picker and Story 40's
reference-anchored depth grading consume. Pure functions with an injectable ``root``
(defaults to ``settings.questions_root``), mirroring ``mockmate.storage``.
:func:`get_question_bank` is the cached process-wide accessor those callers share
(``llm/depth.py`` resolves every answer's ``question_id`` against it).

No Gradio, no scoring — just load-and-index.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import ValidationError

from mockmate.config import get_settings
from mockmate.models import Question

BANK_GLOB = "*.json"


def _resolve_root(root: Path | None) -> Path:
    """Fall back to config when the caller does not inject a root."""
    return get_settings().questions_root if root is None else root


@dataclass(frozen=True)
class QuestionBank:
    """Immutable index over the questions author wrote, in bank order.

    Lookup surfaces: unique ``roles`` (sorted), all questions for one role
    (bank order preserved), and a single question by id.
    """

    questions: tuple[Question, ...]

    @classmethod
    def load_from_dir(cls, root: Path | None = None) -> QuestionBank:
        """Load + validate every ``*.json`` file under ``root``.

        Files are read in sorted path order for determinism; questions keep their
        in-file order. Raises ``ValueError`` for: an empty bank directory, a file
        without a valid JSON array, an entry that fails :class:`Question` validation,
        or a duplicate question id anywhere in the bank.
        """
        bank_root = _resolve_root(root)
        files = sorted(bank_root.glob(BANK_GLOB))
        if not files:
            raise ValueError(f"no question files found in {bank_root}")
        questions: list[Question] = []
        seen: dict[str, Path] = {}
        for path in files:
            try:
                raw = json.loads(path.read_text())
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path}: {exc}") from exc
            if not isinstance(raw, list):
                raise ValueError(f"{path} must contain a JSON array of questions")
            for item in raw:
                try:
                    question = Question.from_dict(item)
                except ValidationError as exc:
                    raise ValueError(f"invalid question in {path}: {exc}") from exc
                if question.id in seen:
                    raise ValueError(
                        f"duplicate question id {question.id!r} in {path.name} "
                        f"(first defined in {seen[question.id].name})"
                    )
                seen[question.id] = path
                questions.append(question)
        return cls(questions=tuple(questions))

    def roles(self) -> list[str]:
        """All distinct roles in the bank, sorted alphabetically."""
        return sorted({q.role for q in self.questions})

    def questions_for_role(self, role: str) -> list[Question]:
        """Every question for ``role``, in the order the author wrote it."""
        return [q for q in self.questions if q.role == role]

    def get(self, question_id: str) -> Question:
        """Return the question with ``question_id``; ``KeyError`` if unknown."""
        for q in self.questions:
            if q.id == question_id:
                return q
        raise KeyError(question_id)

    def __len__(self) -> int:
        return len(self.questions)

    def __iter__(self):
        return iter(self.questions)


@lru_cache(maxsize=1)
def get_question_bank() -> QuestionBank:
    """Process-wide bank from the configured ``Settings.questions_root``.

    The cached app accessor, mirroring ``get_settings`` / ``get_rubric`` /
    ``get_client``. Loading and validating the whole bank per answer would repeat
    that work for every segment of every session; the bank is immutable (a frozen
    dataclass of frozen models), so one process-wide instance is safe to share.
    """
    return QuestionBank.load_from_dir()
