"""Epic 6a / Story 32: delivery-rollup tests — weighted math, partial coverage,
graceful None, and the session-level mean (approved option A: per-answer scores
are one equal data point each, unscored answers are skipped).

Weights come from the real ``docs/rubric.md`` via the loader — the same
weighted mean as the rubric's output-contract example (2 + 3 → 2.6).
"""

from __future__ import annotations

from mockmate.models import AnswerResult, CompetencyScore, CompetencyScores, OverallScore
from mockmate.scoring import aggregate
from mockmate.scoring.rubric import Rubric, get_rubric

RUBRIC = get_rubric()


def competencies(
    *, presence: int | None = None, communication: int | None = None
) -> CompetencyScores:
    """Delivery competencies only — content ones stay at their unscored defaults."""
    cs = CompetencyScores()
    if presence is not None:
        cs.presence = CompetencyScore(score=presence)
    if communication is not None:
        cs.communication = CompetencyScore(score=communication)
    return cs


def result(answer_id: str, delivery: float | None) -> AnswerResult:
    return AnswerResult(
        answer_id=answer_id,
        question_id="q_001",
        competencies=CompetencyScores(),
        overall=OverallScore(delivery_score=delivery),
    )


class TestDeliveryScore:
    def test_contract_example(self):
        # rubric.md output contract: presence 2 + communication 3 → 2.6
        assert aggregate.delivery_score(competencies(presence=2, communication=3), RUBRIC) == 2.6

    def test_renormalizes_over_available_weight(self):
        assert aggregate.delivery_score(competencies(presence=3), RUBRIC) == 3.0
        assert aggregate.delivery_score(competencies(communication=4), RUBRIC) == 4.0

    def test_mixed_scores_use_full_delivery_weight(self):
        assert aggregate.delivery_score(competencies(presence=1, communication=1), RUBRIC) == 1.0
        assert aggregate.delivery_score(competencies(presence=4, communication=2), RUBRIC) == 2.9

    def test_nothing_scored_is_none(self):
        assert aggregate.delivery_score(competencies(), RUBRIC) is None

    def test_unscored_competency_is_skipped_not_zeroed(self):
        # an unscored communication must not drag the mean down as a zero
        assert aggregate.delivery_score(competencies(presence=4), RUBRIC) == 4.0

    def test_without_weights_is_none(self):
        assert aggregate.delivery_score(competencies(presence=4, communication=3), Rubric()) is None


class TestOverallScore:
    def test_fills_delivery_score_and_keeps_full_null(self):
        overall = aggregate.overall_score(competencies(presence=2, communication=3), RUBRIC)
        assert overall.delivery_score == 2.6
        assert overall.full_score is None
        assert overall.recommendation == "delivery-only"

    def test_all_unscored_keeps_honest_none_delivery(self):
        overall = aggregate.overall_score(competencies(), RUBRIC)
        assert overall.delivery_score is None
        assert overall.full_score is None

    def test_round_trips_through_dict(self):
        overall = aggregate.overall_score(competencies(presence=2, communication=3), RUBRIC)
        assert OverallScore.from_dict(overall.to_dict()) == overall


class TestSessionRollup:
    def test_mean_of_per_answer_scores_skipping_unscored(self):
        scores = aggregate.session_delivery_score(
            [result("a_1", 2.6), result("a_2", 3.4), result("a_3", None)]
        )
        assert scores == 3.0

    def test_all_unscored_is_none(self):
        assert aggregate.session_delivery_score([result("a_1", None), result("a_2", None)]) is None

    def test_no_results_is_none(self):
        assert aggregate.session_delivery_score([]) is None

    def test_session_overall_none_without_answers(self):
        assert aggregate.session_overall([]) is None

    def test_session_overall_contract(self):
        overall = aggregate.session_overall([result("a_1", 2.6), result("a_2", 3.4)])
        assert overall is not None
        assert overall.delivery_score == 3.0
        assert overall.full_score is None
        assert overall.recommendation == "delivery-only"

    def test_uneven_coverage_never_overweights_one_answer(self):
        # answer 1 fully scored (1,1); answer 2 presence-only (4). Their per-answer
        # scores are 1.0 and 4.0. Option A: mean → 2.5. A re-aggregation of raw
        # competency scores would over-weight answer 1's lone communication datum
        # and yield 1.6 — the misleading number this story deliberately avoids.
        a1 = aggregate.overall_score(competencies(presence=1, communication=1), RUBRIC)
        a2 = aggregate.overall_score(competencies(presence=4), RUBRIC)
        assert a1.delivery_score == 1.0
        assert a2.delivery_score == 4.0
        session = aggregate.session_delivery_score(
            [result("a_1", a1.delivery_score), result("a_2", a2.delivery_score)]
        )
        assert session == 2.5
