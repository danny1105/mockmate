"""Epic 6a / Story 32: roll the scored delivery competencies into an honest
per-answer ``delivery_score`` and a session-wide headline, per docs/rubric.md.

Only Presence and Communication are scored in the free/no-LLM build; the content
competencies (technical_depth, structure, ownership) stay ``None`` until Epic 7,
so the rollup is deliberately *delivery-only*: a weighted mean over whichever
delivery competencies are scored, renormalized by the weight actually available
in that answer — never a fake full score, never a zero for an unscored slot.

Single source of truth for the session headline (approved option A): the session
number is the **mean of the per-answer delivery scores**, skipping unscored
answers — the per-answer :func:`delivery_score` is reused as one equal data
point per answer. It is deliberately *not* a re-aggregation of raw competency
scores, so a competency measured in only one answer can never dominate the
session number (a re-aggregation over-weights it, which misleads when coverage
is uneven across answers — common given partial measurability).
"""

from __future__ import annotations

from mockmate.models import AnswerResult, CompetencyScores, OverallScore
from mockmate.scoring.rubric import Rubric

#: Output-contract keys whose weights count toward the delivery score.
_DELIVERY_KEYS: tuple[str, ...] = ("presence", "communication")


def delivery_score(competencies: CompetencyScores, rubric: Rubric) -> float | None:
    """Weighted 1–4 delivery score over the *scored* delivery competencies.

    Weights come from ``rubric.weights`` (Story 20a loads them from
    docs/rubric.md); numerator and denominator both use only the weight actually
    scored, so an answer with only Presence measurable yields Presence's own
    score, not a diluted average. ``None`` when neither delivery competency is
    scored or neither has a weight — the grader reports "not scored", never a
    made-up number. One decimal, matching the rubric's output-contract example
    (``2.6``).
    """
    weighted = 0.0
    total_weight = 0.0
    for key in _DELIVERY_KEYS:
        competency = getattr(competencies, key)
        weight = rubric.weights.get(key)
        if competency.score is None or weight is None or weight <= 0:
            continue
        weighted += weight * competency.score
        total_weight += weight
    if total_weight == 0:
        return None
    return round(weighted / total_weight, 1)


def overall_score(competencies: CompetencyScores, rubric: Rubric) -> OverallScore:
    """The per-answer output-contract rollup (fills ``OverallScore.delivery_score``).

    ``full_score`` stays ``None`` — it needs Epic 7's content competencies. The
    recommendation stays at the rubric's honest default; the UI translates it to
    human wording, never the literal string.
    """
    return OverallScore(
        delivery_score=delivery_score(competencies, rubric),
        full_score=None,
        recommendation="delivery-only",
    )


def session_delivery_score(results: list[AnswerResult]) -> float | None:
    """Mean of the per-answer delivery scores, skipping unscored answers.

    Each scored answer is one equal data point (option A); answers whose
    ``delivery_score`` is ``None`` are skipped, never counted as zeros.
    ``None`` when no answer was scored.
    """
    scored = [
        result.overall.delivery_score
        for result in results
        if result.overall.delivery_score is not None
    ]
    if not scored:
        return None
    return round(sum(scored) / len(scored), 1)


def session_overall(results: list[AnswerResult]) -> OverallScore | None:
    """The session-wide headline rollup, or ``None`` when there are no answers.

    With at least one answer this always returns an :class:`OverallScore`; its
    ``delivery_score`` is the option-A mean (``None`` when no answer was
    scored). Display gates on ``delivery_score``, so nothing fake is shown.
    """
    if not results:
        return None
    return OverallScore(
        delivery_score=session_delivery_score(results),
        full_score=None,
        recommendation="delivery-only",
    )
