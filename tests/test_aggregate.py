"""Epic 6a / Story 32 + Epic 7 / Story 41b: rollup tests.

Story 32 covers the delivery score: weighted math, partial coverage, graceful
None, and the session-level mean (approved option A — per-answer scores are one
equal data point each, unscored answers skipped).

Story 41b covers the full score, which is gated on **finality** rather than
coverage: a PENDING competency withholds the number, a NOT_APPLICABLE one drops
out of the denominator and the rest is renormalized (so a behavioral answer is
legitimately scored over 0.70 of the rubric and reports that). Conflating the two
is the failure this file exists to prevent. Weights come from the real
``docs/rubric.md`` via the loader.
"""

from __future__ import annotations

from mockmate.models import (
    AnswerResult,
    CompetencyScore,
    CompetencyScores,
    CompetencyStatus,
    OverallScore,
)
from mockmate.scoring import aggregate
from mockmate.scoring.rubric import Rubric, get_rubric

RUBRIC = get_rubric()

#: Story 41b's decision, restated as arithmetic: a behavioral answer drops
#: Technical Depth's 0.30 weight from the denominator, leaving 0.70 covered.
BEHAVIORAL_COVERAGE = 0.70


def resolved(
    *,
    presence: int = 3,
    communication: int = 3,
    technical_depth: int | None = 3,
    structure: int = 3,
    ownership: int = 3,
    depth_status: CompetencyStatus = CompetencyStatus.SCORED,
) -> CompetencyScores:
    """Five final competencies — all SCORED, or depth explicitly NOT_APPLICABLE."""
    return CompetencyScores(
        presence=CompetencyScore(score=presence),
        communication=CompetencyScore(score=communication),
        technical_depth=CompetencyScore(score=technical_depth, status=depth_status),
        structure=CompetencyScore(score=structure),
        ownership=CompetencyScore(score=ownership),
    )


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


def uniform(score: int = 4) -> CompetencyScores:
    """All five scored at the same value — the common "everything landed" case."""
    return resolved(
        presence=score,
        communication=score,
        technical_depth=score,
        structure=score,
        ownership=score,
    )


def behavioral(**kwargs) -> CompetencyScores:
    """A resolved answer whose Technical Depth is NOT_APPLICABLE (no reference points).

    Defaults to the other four at 4, so a test can state the one thing it cares
    about — that depth's weight left the denominator and the rest still scored.
    """
    defaults = {"presence": 4, "communication": 4, "structure": 4, "ownership": 4}
    return resolved(
        technical_depth=None,
        depth_status=CompetencyStatus.NOT_APPLICABLE,
        **{**defaults, **kwargs},
    )


def scored_result(answer_id: str, **scores) -> AnswerResult:
    """An answer whose competencies are resolved at the given scores, rolled up."""
    cs = resolved(**scores)
    return AnswerResult(
        answer_id=answer_id,
        question_id="q_001",
        competencies=cs,
        overall=aggregate.overall_score(cs, RUBRIC),
    )


def uniform_result(answer_id: str, score: int) -> AnswerResult:
    return scored_result(
        answer_id, presence=score, communication=score, technical_depth=score,
        structure=score, ownership=score,
    )


class TestSessionFullRollup:
    def test_mean_of_per_answer_full_scores_skipping_unresolved(self):
        strong = uniform_result("a_1", 4)
        weak = uniform_result("a_2", 1)

        assert aggregate.session_full_score([strong, result("a_3", None)]) == 4.0
        assert aggregate.session_full_score([strong, weak]) == 2.5
        assert aggregate.session_full_score([]) is None

    def test_all_unresolved_is_none(self):
        assert aggregate.session_full_score([result("a_1", None), result("a_2", None)]) is None
        assert aggregate.session_full_coverage([result("a_1", None)]) is None

    def test_mixed_session_averages_coverage_over_resolved_answers(self):
        """Q4=(a): mean of per-answer coverage, so 3 technical + 2 behavioral
        reports 0.88 rather than 1.0 or the union's misleading full coverage."""
        technical = uniform_result("a_1", 3)
        behavior = scored_result("a_2", technical_depth=None,
                                 depth_status=CompetencyStatus.NOT_APPLICABLE)

        assert aggregate.session_full_coverage(
            [technical] * 3 + [behavior] * 2
        ) == 0.88
        assert aggregate.session_full_coverage([technical]) == 1.0
        assert aggregate.session_full_coverage([behavior]) == BEHAVIORAL_COVERAGE

    def test_session_overall_reports_both_numbers(self):
        overall = aggregate.session_overall([uniform_result("a_1", 4), uniform_result("a_2", 1)])

        assert overall is not None
        assert overall.full_score == 2.5
        assert overall.full_coverage == 1.0
        assert overall.recommendation == "Hire"

    def test_session_overall_falls_back_when_nothing_resolved(self):
        overall = aggregate.session_overall([result("a_1", 2.6)])

        assert overall is not None
        assert overall.delivery_score == 2.6
        assert overall.full_score is None
        assert overall.full_coverage is None
        assert overall.recommendation == "delivery-only"


class TestFullScore:
    """Story 41b: the full score is gated on finality, not on coverage."""

    def test_all_five_scored_is_the_weighted_mean(self):
        # 0.15*2 + 0.20*3 + 0.30*4 + 0.20*2 + 0.15*4 = 3.1 over all 1.0 of weight
        cs = resolved(presence=2, communication=3, technical_depth=4, structure=2, ownership=4)

        assert aggregate.full_score(cs, RUBRIC) == 3.1
        assert aggregate.full_coverage(cs, RUBRIC) == 1.0

    def test_fully_resolved_covers_the_whole_rubric(self):
        assert aggregate.full_coverage(uniform(), RUBRIC) == 1.0

    def test_a_pending_competency_withholds_the_score(self):
        """The gate: an open question withholds the number rather than reporting a
        verdict over the weight that happened to arrive."""
        cs = resolved()
        cs.ownership = CompetencyScore(note="LLM required")

        assert aggregate.full_score(cs, RUBRIC) is None
        assert aggregate.full_coverage(cs, RUBRIC) is None

    def test_a_pending_delivery_competency_also_withholds(self):
        cs = resolved()
        cs.presence = CompetencyScore(note="no face detected")

        assert aggregate.full_score(cs, RUBRIC) is None

    def test_unresolved_answer_keeps_the_delivery_only_fallback(self):
        cs = resolved()
        cs.presence = CompetencyScore(note="no face detected")

        overall = aggregate.overall_score(cs, RUBRIC)

        assert overall.delivery_score == 3.0
        assert overall.full_score is None
        assert overall.recommendation == "delivery-only"

    def test_behavioral_answer_renormalizes_over_remaining_weight(self):
        """NOT_APPLICABLE is settled, not unknown: depth's 0.30 leaves the
        denominator and the rest is renormalized, so the score is still real."""
        # 0.15*4 + 0.20*4 + 0.20*4 + 0.15*4 = 2.8 over 0.70 of the weight
        overall = aggregate.overall_score(behavioral(), RUBRIC)

        assert overall.full_score == 4.0
        assert overall.full_coverage == BEHAVIORAL_COVERAGE

    def test_pending_and_not_applicable_are_never_conflated(self):
        """Same score=None, opposite meaning: one withholds, the other renorms."""
        pending = resolved()
        pending.structure = CompetencyScore(note="LLM required")

        assert aggregate.full_score(pending, RUBRIC) is None
        assert aggregate.full_score(behavioral(), RUBRIC) is not None

    def test_without_weights_is_none(self):
        assert aggregate.full_score(resolved(), Rubric(weights={})) is None

    def test_a_scored_competency_with_no_weight_withholds_everything(self):
        """A scored competency with no weight would silently leave the denominator
        while coverage still read 1.0 — the "looks full but isn't" shape."""
        cs = uniform()
        rubric = Rubric(weights={**RUBRIC.weights, "ownership": 0.0})

        assert aggregate.full_score(cs, rubric) is None
        assert aggregate.full_coverage(cs, rubric) is None

    def test_coverage_never_outruns_the_score(self):
        """full_coverage reuses full_score's gate, so the pair is all-or-nothing."""
        for cs in (resolved(), behavioral()):
            assert (aggregate.full_score(cs, RUBRIC) is None) == (
                aggregate.full_coverage(cs, RUBRIC) is None
            )


class TestRecommendation:
    def test_a_uniform_answer_lands_in_the_top_band(self):
        assert aggregate.overall_score(uniform(), RUBRIC).recommendation == "Strong hire"

    def test_every_band_edge_maps_to_the_rubric(self):
        """The rubric's own rows, including the 1.74/1.75 boundary that only the
        separate `< 1.75` row (and ``hi_closed``) can get right."""
        for score, label in [
            (1.0, "Strong no hire"),
            (1.74, "Strong no hire"),
            (1.75, "No hire"),
            (2.49, "No hire"),
            (2.5, "Hire"),
            (3.24, "Hire"),
            (3.25, "Strong hire"),
            (4.0, "Strong hire"),
        ]:
            assert aggregate._band_label(score, RUBRIC.overall_bands) == label, score

    def test_score_is_rounded_before_the_lookup(self):
        """The displayed number and the recommendation must agree. These scores
        weigh out at 2.45; the contract shows one decimal, so the answer reads 2.5
        and must be graded on 2.5 ("Hire") — not on the raw 2.45 ("No hire")."""
        overall = aggregate.overall_score(
            resolved(presence=2, communication=2, technical_depth=3, structure=2, ownership=3),
            RUBRIC,
        )

        assert overall.full_score == 2.5
        assert overall.recommendation == "Hire"

    def test_a_score_in_a_band_gap_still_gets_a_verdict(self):
        """0.15*1+0.20*1+0.30*4+0.20*4+0.15*1 is 2.4999999999999996 in binary
        floating point, which falls in the gap between the 2.50 and 2.49 rows and
        matches no band at all. Rounding first is what keeps that from producing a
        silently verdict-less answer."""
        overall = aggregate.overall_score(
            resolved(presence=1, communication=1, technical_depth=4, structure=4, ownership=1),
            RUBRIC,
        )

        assert overall.full_score == 2.5
        assert overall.recommendation == "Hire"

    def test_missing_bands_fall_back_rather_than_invent_a_verdict(self):
        rubric = Rubric(weights=RUBRIC.weights, overall_bands=[])

        overall = aggregate.overall_score(uniform(), rubric)

        assert overall.full_score == 4.0
        assert overall.recommendation == "delivery-only"
