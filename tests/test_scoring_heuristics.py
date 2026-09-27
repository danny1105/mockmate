"""Epic 4 / Story 20b: voice-scoring tests — band math, evidence, contract shape.

``score_voice`` is fed hand-built VoiceMetrics so each rubric band, the minimum-
subscore combination, the silence cap, and the presence penalty matrix are
verified exactly. ``score_answer`` is the AnswerResult adapter (ids, unscored
``overall``, dict round-trip). All thresholds come from the real
``docs/rubric.md`` via the loader.
"""

from __future__ import annotations

import pytest

from mockmate.models import (
    AnswerMeta,
    AnswerResult,
    CompetencyScore,
    FillerMetrics,
    LLMContentScores,
    PaceMetrics,
    PauseMetrics,
    PitchEnergyMetrics,
    VoiceMetrics,
)
from mockmate.scoring import heuristics
from mockmate.scoring.rubric import Rubric, get_rubric

RUBRIC = get_rubric()


def _voice(
    *,
    wpm: float | None = None,
    filler_rate: float | None = None,
    longest: float = 0.0,
    pitch_energy: PitchEnergyMetrics | None = None,
) -> VoiceMetrics:
    data: dict = {"pitch_energy": pitch_energy}
    if wpm is not None:
        data["pace"] = PaceMetrics(wpm=wpm, word_count=5, speaking_seconds=5.0)
    if filler_rate is not None:
        data["fillers"] = FillerMetrics(count=1, rate_per_minute=filler_rate, speaking_seconds=5.0)
    if longest > 0:
        data["pauses"] = PauseMetrics(count=1, total_seconds=longest, longest_seconds=longest)
    return VoiceMetrics(**data)


def _pitch(ratio: float) -> PitchEnergyMetrics:
    return PitchEnergyMetrics(
        duration_seconds=2.0,
        pitch_mean_hz=200.0,
        pitch_std_hz=5.0,
        pitch_voiced_seconds=1.8,
        energy_mean_rms=0.2,
        energy_std_rms=0.05,
        energy_half1_rms=0.2,
        energy_half2_rms=0.2 * ratio,
        energy_half2_over_half1=ratio,
    )


def _meta(voice: VoiceMetrics | None) -> AnswerMeta:
    return AnswerMeta(
        answer_id="a_001",
        question_id="q_001",
        start_ts=0.0,
        end_ts=10.0,
        audio_path="/media/a_001.wav",
        video_path="/media/a_001.mp4",
        voice=voice,
    )


class TestCommunication:
    def test_wpm_bands(self):
        # (wpm, expected band). Boundaries from docs/rubric.md band text.
        cases = [
            (80.0, 1), (90.0, 2), (100.0, 2), (110.0, 3), (115.0, 3),
            (120.0, 4), (130.0, 4), (160.0, 4), (165.0, 3), (175.0, 2),
            (190.0, 2), (195.0, 1),
        ]
        for wpm, expected in cases:
            result = heuristics.score_voice(_voice(wpm=wpm, filler_rate=2.0), RUBRIC)
            assert result.communication.score == expected, f"wpm={wpm}"

    def test_filler_bands(self):
        cases = [(2.0, 4), (3.0, 3), (4.0, 3), (6.0, 2), (8.0, 2), (12.0, 1), (13.0, 1)]
        for rate, expected in cases:
            result = heuristics.score_voice(_voice(wpm=130.0, filler_rate=rate), RUBRIC)
            assert result.communication.score == expected, f"filler_rate={rate}"

    def test_worst_signal_drives_the_band(self):
        result = heuristics.score_voice(_voice(wpm=130.0, filler_rate=8.0), RUBRIC)

        assert result.communication.score == 2  # WPM=4, fillers=2 → 2

    def test_silence_flag_gates_the_cap(self):
        under = heuristics.score_voice(_voice(wpm=140.0, filler_rate=2.0, longest=1.0), RUBRIC)
        over = heuristics.score_voice(_voice(wpm=140.0, filler_rate=2.0, longest=4.0), RUBRIC)

        assert under.communication.score == 4
        assert over.communication.score == 2
        assert any("longest pause" in line for line in over.communication.evidence)

    def test_fillers_only_scoring(self):
        result = heuristics.score_voice(_voice(filler_rate=2.0), RUBRIC)

        assert result.communication.score == 4
        assert any("fillers/min" in line for line in result.communication.evidence)

    def test_no_signals_is_unscored(self):
        result = heuristics.score_voice(_voice(), RUBRIC)

        assert result.communication.score is None
        assert result.communication.note == "no voice metrics"

    def test_evidence_cites_values_and_anchors(self):
        result = heuristics.score_voice(_voice(wpm=138.0, filler_rate=4.1), RUBRIC)

        evidence = "\n".join(result.communication.evidence)
        assert "WPM 138.0" in evidence
        assert "ideal 120-160" in evidence
        assert "4.1 fillers/min" in evidence
        assert "target <=5" in evidence


class TestPresence:
    def test_steady_energy_is_band_three(self):
        result = heuristics.score_voice(_voice(pitch_energy=_pitch(0.95)), RUBRIC)

        assert result.presence.score == 3
        assert any("steady" in line for line in result.presence.evidence)

    def test_dropoff_is_band_two(self):
        result = heuristics.score_voice(_voice(pitch_energy=_pitch(0.5)), RUBRIC)

        assert result.presence.score == 2
        assert any("dropped" in line for line in result.presence.evidence)

    def test_long_pause_is_band_two(self):
        result = heuristics.score_voice(_voice(pitch_energy=_pitch(0.95), longest=4.0), RUBRIC)

        assert result.presence.score == 2

    def test_dropoff_and_long_pause_is_band_one(self):
        result = heuristics.score_voice(_voice(pitch_energy=_pitch(0.5), longest=4.0), RUBRIC)

        assert result.presence.score == 1

    def test_no_measurable_signals_stays_baseline(self):
        result = heuristics.score_voice(_voice(), RUBRIC)

        assert result.presence.score == 3

    def test_note_explains_body_aware_scope(self):
        result = heuristics.score_voice(_voice(pitch_energy=_pitch(0.95)), RUBRIC)

        assert result.presence.note is not None
        assert "body signals" in result.presence.note
        assert "never penalized" in result.presence.note


class TestScoreVoice:
    def test_content_competencies_stay_null_llm(self):
        result = heuristics.score_voice(_voice(wpm=130.0, filler_rate=2.0), RUBRIC)

        for name in ("technical_depth", "structure", "ownership"):
            score = getattr(result, name)
            assert score.score is None
            assert score.note == "LLM required"
            assert score.flags == []

    def test_no_voice_metrics_blocks_delivery_scores(self):
        result = heuristics.score_voice(None, RUBRIC)

        assert result.presence.score is None
        assert result.presence.note == "no voice metrics"
        assert result.communication.score is None
        assert result.communication.note == "no voice metrics"

    def test_output_contract_keys(self):
        result = heuristics.score_voice(_voice(wpm=130.0, filler_rate=2.0), RUBRIC)

        assert set(result.to_dict()) == {
            "presence", "communication", "technical_depth", "structure", "ownership",
        }


class TestScoreAnswer:
    def test_composes_output_contract(self):
        voice = _voice(wpm=130.0, filler_rate=2.0, pitch_energy=_pitch(0.95), longest=1.0)
        result = heuristics.score_answer(_meta(voice), RUBRIC)

        assert result.answer_id == "a_001"
        assert result.question_id == "q_001"
        assert result.competencies.presence.score == 3
        assert result.competencies.communication.score == 4
        assert result.overall.delivery_score is None  # Story 32 rollup, not faked here

    def test_round_trips_through_dict(self):
        voice = _voice(wpm=138.0, filler_rate=4.1, pitch_energy=_pitch(0.5), longest=4.2)
        result = heuristics.score_answer(_meta(voice), RUBRIC)

        assert AnswerResult.from_dict(result.to_dict()) == result

    def test_merges_llm_content_scores(self):
        voice = _voice(wpm=130.0, filler_rate=2.0, pitch_energy=_pitch(0.95), longest=1.0)
        meta = _meta(voice).model_copy(
            update={
                "llm_content": LLMContentScores(
                    structure=CompetencyScore(score=3, evidence=["clear STAR arc"]),
                    ownership=CompetencyScore(score=2, evidence=["mostly we"]),
                    technical_depth=CompetencyScore(
                        score=3, evidence=["covered [1]: names an algorithm"]
                    ),
                )
            }
        )

        result = heuristics.score_answer(meta, RUBRIC)

        assert result.competencies.structure.score == 3
        assert result.competencies.structure.evidence == ["clear STAR arc"]
        assert result.competencies.ownership.score == 2
        assert result.competencies.technical_depth.score == 3
        assert result.competencies.technical_depth.evidence == ["covered [1]: names an algorithm"]
        assert result.competencies.presence.score == 3  # delivery untouched

    def test_depth_not_applicable_survives_the_merge(self):
        """A behavioral question's "not applicable" note is an honest final answer."""
        voice = _voice(wpm=130.0, filler_rate=2.0, pitch_energy=_pitch(0.95), longest=1.0)
        meta = _meta(voice).model_copy(
            update={
                "llm_content": LLMContentScores(
                    technical_depth=CompetencyScore(note="Technical Depth: not applicable — …")
                )
            }
        )

        result = heuristics.score_answer(meta, RUBRIC)

        assert result.competencies.technical_depth.score is None
        assert "not applicable" in (result.competencies.technical_depth.note or "")

    def test_content_stays_null_without_llm_content(self):
        result = heuristics.score_answer(_meta(_voice(wpm=130.0)), RUBRIC)

        for name in ("technical_depth", "structure", "ownership"):
            assert getattr(result.competencies, name).score is None
            assert getattr(result.competencies, name).note == "LLM required"


class TestMissingKnob:
    def test_wpm_scoring_fails_loudly_on_missing_knob(self):
        with pytest.raises(ValueError, match="wpm_band2_low"):
            heuristics.score_voice(_voice(wpm=130.0, filler_rate=2.0), Rubric())

    def test_presence_scoring_fails_loudly_on_missing_knob(self):
        with pytest.raises(ValueError, match="energy_dropoff_ratio"):
            heuristics.score_voice(_voice(pitch_energy=_pitch(0.5)), Rubric())
