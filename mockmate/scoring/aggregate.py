"""Epic 6a / Story 32 + Epic 7 / Story 41b: the per-answer rollups.

Story 32: roll the scored delivery competencies into ``delivery_score`` — a
weighted mean over whichever delivery competencies are scored, renormalized by
the weight actually available in that answer, never a zero for an unscored slot.

Story 41b: the full rollup, which answers a different question. ``full_score``
spans all five competencies and is gated on **finality**, not on coverage:

- a **pending** competency withholds the number entirely. Reporting a weighted
  mean over the weight that happened to arrive would present an incomplete
  verdict as a whole one.
- a **not applicable** competency is settled rather than unknown, so it drops out
  of the denominator and the rest is renormalized. That is what lets a behavioral
  answer (no reference points, so no Technical Depth) score legitimately over
  0.70 of the rubric — with ``full_coverage`` saying so.

Conflating those two states is the failure this module is built to prevent, so
they are told apart by :class:`~mockmate.models.CompetencyStatus` rather than by
reading ``score is None``.
"""

from __future__ import annotations

from mockmate.models import AnswerResult, CompetencyScores, CompetencyStatus, OverallScore
from mockmate.scoring.rubric import OverallBand, Rubric

#: Output-contract keys whose weights count toward the delivery score.
_DELIVERY_KEYS: tuple[str, ...] = ("presence", "communication")

#: Every output-contract key, in rubric weight order — the full rollup's inputs.
_ALL_KEYS: tuple[str, ...] = (
    "presence",
    "communication",
    "technical_depth",
    "structure",
    "ownership",
)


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


def full_score(competencies: CompetencyScores, rubric: Rubric) -> float | None:
    """Weighted 1–4 mean over all five competencies, gated on **finality**.

    Every competency must be final (SCORED or NOT_APPLICABLE) or this returns
    ``None``: a PENDING competency withholds the number rather than reporting a
    verdict over the weight that happens to have arrived. A NOT_APPLICABLE
    competency is different in kind — it is settled, not unknown — so it drops out
    of the denominator and the remaining weight is renormalized. That is what
    makes a behavioral answer (no reference points, so no Technical Depth)
    legitimately scoreable over 0.70 of the rubric, with
    :func:`full_coverage` reporting exactly that.

    One decimal, like :func:`delivery_score`, so the number shown and the band it
    lands in cannot disagree.
    """
    weighted = 0.0
    total_weight = 0.0
    for key in _ALL_KEYS:
        competency = getattr(competencies, key)
        if competency.status is CompetencyStatus.PENDING:
            return None
        if competency.status is not CompetencyStatus.SCORED:
            continue  # not applicable: settled, and its weight leaves the denominator
        weight = rubric.weights.get(key)
        if weight is None or weight <= 0:
            # A scored competency with no weight would silently leave the
            # denominator while coverage still read 1.0 — the "looks full but
            # isn't" shape. The loader requires all five rows, so this only
            # happens with a hand-built rubric; withhold rather than imply.
            return None
        weighted += weight * competency.score
        total_weight += weight
    if total_weight == 0:
        return None
    return round(weighted / total_weight, 1)


def full_coverage(competencies: CompetencyScores, rubric: Rubric) -> float | None:
    """The rubric weight ``full_score`` actually spans, or ``None`` if withheld.

    1.0 when all five are SCORED; lower when a competency is NOT_APPLICABLE and
    its weight leaves the denominator (0.70 on a behavioral answer). A PENDING
    competency withholds the score *and* the coverage, so the pair is never
    half-reported — same gate as :func:`full_score`, so a real score can never
    arrive without its coverage. Rounded to 2dp because the weights are decimal
    and their sum is not exact in binary floating point.
    """
    if full_score(competencies, rubric) is None:
        return None
    total = sum(rubric.weights.get(key, 0.0) for key in _ALL_KEYS)
    covered = sum(
        rubric.weights.get(key, 0.0)
        for key in _ALL_KEYS
        if getattr(competencies, key).status is CompetencyStatus.SCORED
    )
    return round(covered / total, 2)


def _band_label(score: float, bands: list[OverallBand]) -> str | None:
    """The rubric's verdict for a weighted score, honouring each band's bounds.

    Mirrors the lookup semantics the band rows were parsed with, including
    ``hi_closed``: the rubric's ``< 1.75`` and ``1.75–2.49`` share a boundary, so
    exactly 1.75 is "No hire". The score is rounded before matching, so the
    recommendation always agrees with the number displayed beside it. No band
    matches → ``None``, which the caller turns into the delivery-only fallback
    rather than guessing a verdict.
    """
    for band in bands:
        if band.lo is not None and score < band.lo:
            continue
        if band.hi is not None:
            if score > band.hi or (score == band.hi and not band.hi_closed):
                continue
        return band.label
    return None


def overall_score(competencies: CompetencyScores, rubric: Rubric) -> OverallScore:
    """The per-answer output-contract rollup: the delivery score and, when the
    answer is fully resolved, the full score.

    ``recommendation`` comes from the rubric's own band list and only when a
    ``full_score`` exists — an unresolved answer keeps the honest
    "delivery-only" default rather than a verdict nobody earned. The UI
    translates the label to human wording, never the literal string.
    """
    full = full_score(competencies, rubric)
    return OverallScore(
        delivery_score=delivery_score(competencies, rubric),
        full_score=full,
        full_coverage=full_coverage(competencies, rubric) if full is not None else None,
        recommendation=(_band_label(full, rubric.overall_bands) if full is not None else None)
        or "delivery-only",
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
