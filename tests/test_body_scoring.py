"""Epic 5 / Story 27a: body-aware Presence scoring tests (eye contact + posture).

``score_voice(voice, rubric, body)`` is fed hand-built VoiceMetrics + BodyMetrics
(eye contact percent, spine-angle frames) so the band-4 gate, the ±1 per-signal
deltas, the "% frames upright" math, and the degradation paths are verified
exactly. All thresholds come from the real ``docs/rubric.md`` via the loader.
Gesture scoring and the Story 27b wiring are covered separately.
"""

from __future__ import annotations

from mockmate.models import (
    BodyMetrics,
    EyeContactMetrics,
    PauseMetrics,
    PitchEnergyMetrics,
    PostureMetrics,
    VoiceMetrics,
)
from mockmate.scoring import heuristics
from mockmate.scoring.rubric import get_rubric

RUBRIC = get_rubric()


def _voice(
    *,
    longest: float = 0.0,
    pitch_energy: PitchEnergyMetrics | None = None,
) -> VoiceMetrics:
    data: dict = {"pitch_energy": pitch_energy}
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


def _steady() -> VoiceMetrics:
    """A voice with no penalties: steady energy, no long pause (baseline band 3)."""
    return _voice(pitch_energy=_pitch(0.95))


def _dropped() -> VoiceMetrics:
    """A voice with one penalty: energy dropped to half in the 2nd half."""
    return _voice(pitch_energy=_pitch(0.5))


def _eye(pct: float | None) -> EyeContactMetrics:
    return EyeContactMetrics(
        eye_contact_percent=pct,
        looked_frames=0 if pct is None else 100,
        measurable_frames=0 if pct is None else 100,
    )


def _posture(angles: list[float]) -> PostureMetrics:
    return PostureMetrics(
        spine_angles_deg=angles,
        mean_angle_deg=round(sum(angles) / len(angles), 1) if angles else None,
        measurable_frames=len(angles),
    )


def _body(
    *,
    eye: EyeContactMetrics | None = None,
    posture: PostureMetrics | None = None,
) -> BodyMetrics:
    return BodyMetrics(
        sample_fps=5.0, frame_count=100, eye_contact=eye, posture=posture
    )


class TestEyeContact:
    def test_above_target_is_band_four_unlock(self):
        result = heuristics.score_voice(_steady(), RUBRIC, _body(eye=_eye(78.0)))

        assert result.presence.score == 4
        evidence = "\n".join(result.presence.evidence)
        assert "eye contact 78%" in evidence
        assert "60% target" in evidence

    def test_at_target_is_band_four(self):
        result = heuristics.score_voice(_steady(), RUBRIC, _body(eye=_eye(60.0)))

        assert result.presence.score == 4

    def test_below_target_penalizes_to_band_two(self):
        result = heuristics.score_voice(_steady(), RUBRIC, _body(eye=_eye(40.0)))

        assert result.presence.score == 2
        assert any("eye contact 40% (< 60% target)" in line for line in result.presence.evidence)

    def test_eye_bad_with_voice_drop_is_band_one(self):
        result = heuristics.score_voice(_dropped(), RUBRIC, _body(eye=_eye(20.0)))

        assert result.presence.score == 1

    def test_unmeasurable_eye_is_skipped_not_penalized(self):
        result = heuristics.score_voice(_steady(), RUBRIC, _body(eye=_eye(None)))

        assert result.presence.score == 3
        assert not any("eye contact" in line for line in result.presence.evidence)


class TestPosture:
    def test_upright_fraction_reaches_the_bar(self):
        # all five frames lean at most 10° → upright 100% ≥ posture_upright_frac
        result = heuristics.score_voice(
            _steady(), RUBRIC, _body(posture=_posture([0.0, 5.0, 8.0, 10.0, 12.0]))
        )

        assert result.presence.score == 4
        evidence = "\n".join(result.presence.evidence)
        assert "upright in 100% of frames (band <=15 deg)" in evidence

    def test_upright_fraction_below_the_bar_penalizes(self):
        # 3 of 5 frames within posture_angle_ok=15° → 60% < 0.7 bar
        result = heuristics.score_voice(
            _steady(), RUBRIC, _body(posture=_posture([0.0, 5.0, 10.0, 30.0, 90.0]))
        )

        assert result.presence.score == 2  # 3 - 1 penalty + 0 bonus

    def test_boundary_angle_counts_upright(self):
        # 15° is the tolerance; an exactly-15° frame is inside the band
        result = heuristics.score_voice(
            _steady(), RUBRIC, _body(posture=_posture([15.0, 15.0, 15.0, 15.0]))
        )

        assert result.presence.score == 4

    def test_no_angles_is_skipped(self):
        result = heuristics.score_voice(_steady(), RUBRIC, _body(posture=_posture([])))

        assert result.presence.score == 3
        assert not any("upright" in line for line in result.presence.evidence)


class TestBandFourGate:
    def test_voice_only_stays_capped_at_three(self):
        result = heuristics.score_voice(_steady(), RUBRIC)

        assert result.presence.score == 3

    def test_body_present_but_nothing_measurable_stays_three(self):
        result = heuristics.score_voice(_steady(), RUBRIC, _body())

        assert result.presence.score == 3

    def test_single_strong_body_signal_reaches_four(self):
        # chest-up webcam: only eye contact is measurable, and it is excellent
        result = heuristics.score_voice(_steady(), RUBRIC, _body(eye=_eye(90.0)))

        assert result.presence.score == 4

    def test_any_penalty_blocks_band_four(self):
        # strong eye contact but energy dropped in the 2nd half
        result = heuristics.score_voice(_dropped(), RUBRIC, _body(eye=_eye(90.0)))

        assert result.presence.score == 3

    def test_all_strong_signals_line_up_for_four(self):
        result = heuristics.score_voice(
            _steady(),
            RUBRIC,
            _body(eye=_eye(85.0), posture=_posture([2.0, 4.0, 6.0, 8.0, 10.0])),
        )

        assert result.presence.score == 4

    def test_evidence_cites_mixed_voice_and_body(self):
        result = heuristics.score_voice(_steady(), RUBRIC, _body(eye=_eye(85.0)))

        evidence = "\n".join(result.presence.evidence)
        assert "energy steady" in evidence
        assert "eye contact 85%" in evidence
