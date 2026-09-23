"""Epic 4 / Story 20b: map voice metrics → Presence (voice-only) + Communication
scores (1–4) with evidence, per the rubric loaded by ``scoring/rubric.py``.

Thresholds are READ from the loaded :class:`~mockmate.scoring.rubric.Rubric` —
zero magic numbers here. Content competencies (technical_depth, structure,
ownership) stay ``score=None`` with ``note="LLM required"`` until Epic 7.

Conservative, tunable choices (tuning points to revisit on real footage):
- Communication's band is the **worst** of its measured subscores (WPM,
  fillers/min, long-silence cap).
- Presence is voice-only (energy trajectory + longest pause), capped at 3 —
  band 4 needs Epic 5's eye contact/posture/gestures. Missing signals are never
  penalized; a missing ``VoiceMetrics`` blocks delivery scoring.
"""

from __future__ import annotations

from mockmate.models import (
    AnswerMeta,
    AnswerResult,
    CompetencyScore,
    CompetencyScores,
    OverallScore,
    VoiceMetrics,
)
from mockmate.scoring.rubric import Rubric


def score_voice(voice: VoiceMetrics | None, rubric: Rubric) -> CompetencyScores:
    """Score the delivery competencies Story 20 can judge from voice metrics.

    Communication is fully scored; Presence from the voice-only subset (energy
    trajectory + pause length). technical_depth / structure / ownership stay
    ``None`` with ``note="LLM required"`` (Epic 7). ``voice=None`` → both
    delivery scores ``None`` with ``note="no voice metrics"``.
    """

    content = CompetencyScore(note="LLM required")
    if voice is None:
        unscored = CompetencyScore(note="no voice metrics")
        return CompetencyScores(
            presence=unscored,
            communication=unscored,
            technical_depth=content,
            structure=content,
            ownership=content,
        )
    return CompetencyScores(
        presence=_score_presence(voice, rubric),
        communication=_score_communication(voice, rubric),
        technical_depth=content,
        structure=content,
        ownership=content,
    )


def score_answer(meta: AnswerMeta, rubric: Rubric) -> AnswerResult:
    """Compose the rubric output contract for an answer from its voice metrics.

    ``overall`` is emitted unscored (``delivery_score=None``): the honest
    rollup belongs to Story 32's weighted aggregation, not here.
    """

    return AnswerResult(
        answer_id=meta.answer_id,
        question_id=meta.question_id,
        competencies=score_voice(meta.voice, rubric),
        overall=OverallScore(),
    )


def _score_communication(voice: VoiceMetrics, rubric: Rubric) -> CompetencyScore:
    """Communication = worst of its measured subscores (WPM, fillers, silence cap)."""

    subscores: list[int] = []
    evidence: list[str] = []

    if voice.pace is not None and voice.pace.wpm is not None:
        wpm, line = _wpm_score(voice.pace.wpm, rubric)
        subscores.append(wpm)
        evidence.append(line)
    if voice.fillers is not None and voice.fillers.rate_per_minute is not None:
        fillers, line = _filler_score(voice.fillers.rate_per_minute, rubric)
        subscores.append(fillers)
        evidence.append(line)
    if voice.pauses is not None:
        flag = _required(rubric.silence_flag_seconds, "silence_flag_seconds")
        if voice.pauses.longest_seconds > flag:
            # Cap at band 2 ("occasional long silences"); "frequent silences >4s"
            # (band 1) can't be told from PauseMetrics alone.
            subscores.append(2)
            evidence.append(
                f"longest pause {voice.pauses.longest_seconds:.1f}s (> {flag:.1f}s silence flag)"
            )

    if not subscores:
        return CompetencyScore(note="no voice metrics")
    return CompetencyScore(score=min(subscores), evidence=evidence)


def _score_presence(voice: VoiceMetrics, rubric: Rubric) -> CompetencyScore:
    """Presence from the voice-only subset: energy trajectory + longest pause.

    Starts at band 3 ("energy steady") and penalizes measurable flags: energy
    dropoff in the 2nd half (−1) and a pause over ``silence_flag_seconds`` (−1),
    floored at 1. Band 4 is out of reach without Epic 5 body signals; the note
    says so. Missing signals are never penalized.
    """

    penalty = 0
    evidence: list[str] = []

    if (
        voice.pitch_energy is not None
        and voice.pitch_energy.energy_half2_over_half1 is not None
    ):
        ratio = voice.pitch_energy.energy_half2_over_half1
        flag = _required(rubric.energy_dropoff_ratio, "energy_dropoff_ratio")
        if ratio < flag:
            penalty += 1
            evidence.append(f"energy dropped 2nd half (half2/half1 = {ratio:.2f} < {flag:.1f})")
        else:
            evidence.append(f"energy steady across halves (half2/half1 = {ratio:.2f})")

    if voice.pauses is not None:
        flag = _required(rubric.silence_flag_seconds, "silence_flag_seconds")
        if voice.pauses.longest_seconds > flag:
            penalty += 1
            evidence.append(f"long pause {voice.pauses.longest_seconds:.1f}s (> {flag:.1f}s flag)")

    score = max(1, 3 - penalty)
    return CompetencyScore(
        score=score,
        evidence=evidence,
        note="voice-only perspective; body-language signals land in Epic 5",
    )


def _wpm_score(wpm: float, rubric: Rubric) -> tuple[int, str]:
    """WPM → rubric band (1 if <90 or >190 … 4 if 120–160) + evidence line."""

    lo2 = _required(rubric.wpm_band2_low, "wpm_band2_low")
    lo3 = _required(rubric.wpm_band3_low, "wpm_band3_low")
    hi3 = _required(rubric.wpm_band3_high, "wpm_band3_high")
    hi2 = _required(rubric.wpm_band2_high, "wpm_band2_high")
    ideal_lo, ideal_hi = _required(rubric.wpm_ideal, "wpm_ideal")

    if wpm < lo2 or wpm > hi2:
        score = 1
    elif wpm < lo3 or wpm > hi3:
        score = 2
    elif wpm < ideal_lo or wpm > ideal_hi:
        score = 3
    else:
        score = 4
    return score, f"WPM {wpm:.1f} (ideal {_num(ideal_lo)}-{_num(ideal_hi)})"


def _filler_score(rate: float, rubric: Rubric) -> tuple[int, str]:
    """Fillers/min → rubric band (4 if <3 … 1 if ≥12) + evidence line."""

    b4 = _required(rubric.filler_band4_max, "filler_band4_max")
    b3 = _required(rubric.filler_band3_max, "filler_band3_max")
    b2 = _required(rubric.filler_band2_max, "filler_band2_max")
    if rate < b4:
        score = 4
    elif rate < b3:
        score = 3
    elif rate < b2:
        score = 2
    else:
        score = 1
    target = rubric.filler_per_min_target
    anchor = f" (target <={_num(target)})" if target is not None else ""
    return score, f"{rate:.1f} fillers/min{anchor}"


def _required(value: float | tuple[float, float] | None, knob: str):
    """Return a rubric knob the scorer needs, failing loudly if it is unset."""
    if value is None:
        raise ValueError(f"scoring needs rubric knob that is not set: {knob}")
    return value


def _num(value: float) -> str:
    """Format a float knob without a trailing '.0' (e.g. ideal 120-160)."""
    return str(int(value)) if float(value).is_integer() else f"{value:.1f}"
