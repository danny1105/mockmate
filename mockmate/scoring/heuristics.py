"""Epic 4 / Story 20b (Story 27 activation): map voice + body metrics → Presence
and Communication scores (1–4) with evidence, per the rubric loaded by
``scoring/rubric.py``.

Thresholds are READ from the loaded :class:`~mockmate.scoring.rubric.Rubric` —
zero magic numbers here. Content competencies (technical_depth, structure,
ownership) stay ``score=None`` with ``note="LLM required"`` until Epic 7.

Conservative, tunable choices (tuning points to revisit on real footage):
- Communication's band is the **worst** of its measured subscores (WPM,
  fillers/min, long-silence cap).
- Presence starts at band 3 and moves ±1 per measurable flag: voice energy
  trajectory + longest pause, and Epic 5's body signals (eye contact vs
  ``eye_contact_target``, "% frames upright" from ``spine_angles_deg`` vs
  ``posture_angle_ok`` + ``posture_upright_frac``, gesture ``movement_variance``
  vs ``fidget_variance_max``). Band 4 needs zero bad signals and at least one
  strong measured body signal (voice-only stays capped at 3). Missing or
  unmeasurable signals are never penalized and never block the top score.
"""

from __future__ import annotations

from mockmate.models import (
    AnswerMeta,
    AnswerResult,
    BodyMetrics,
    CompetencyScore,
    CompetencyScores,
    EyeContactMetrics,
    GestureMetrics,
    OverallScore,
    PostureMetrics,
    VoiceMetrics,
)
from mockmate.scoring.rubric import Rubric


def score_voice(
    voice: VoiceMetrics | None,
    rubric: Rubric,
    body: BodyMetrics | None = None,
) -> CompetencyScores:
    """Score the delivery competencies Story 20/27 can judge from metrics.

    Communication is fully scored; Presence combines voice (energy trajectory +
    pause length) with Epic 5's body signals when ``body`` is given (see
    :func:`_score_presence`). Without ``body`` Presence stays voice-only,
    capped at 3. technical_depth / structure / ownership stay ``None`` with
    ``note="LLM required"`` (Epic 7). ``voice=None`` → both delivery scores
    ``None`` with ``note="no voice metrics"``.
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
        presence=_score_presence(voice, rubric, body),
        communication=_score_communication(voice, rubric),
        technical_depth=content,
        structure=content,
        ownership=content,
    )


def score_answer(meta: AnswerMeta, rubric: Rubric) -> AnswerResult:
    """Compose the rubric output contract for an answer from its metrics.

    Feeds both ``meta.voice`` and ``meta.body`` (Story 25'd ``BodyMetrics``) to
    the scorer. ``overall`` is emitted unscored (``delivery_score=None``): the
    honest rollup belongs to Story 32's weighted aggregation, not here.

    When the Epic 7 LLM stages ran (``meta.llm_content``), their Structure,
    Ownership and Technical Depth ``CompetencyScore``s replace the default content
    stubs — filled scores, a final "not applicable" note for a question with no
    reference points, or the ``note="LLM required"`` stub when a stage never ran.
    """

    competencies = score_voice(meta.voice, rubric, meta.body)
    if meta.llm_content is not None:
        if meta.llm_content.structure is not None:
            competencies.structure = meta.llm_content.structure
        if meta.llm_content.ownership is not None:
            competencies.ownership = meta.llm_content.ownership
        if meta.llm_content.technical_depth is not None:
            competencies.technical_depth = meta.llm_content.technical_depth
    return AnswerResult(
        answer_id=meta.answer_id,
        question_id=meta.question_id,
        competencies=competencies,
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


def _score_presence(
    voice: VoiceMetrics,
    rubric: Rubric,
    body: BodyMetrics | None = None,
) -> CompetencyScore:
    """Presence from voice (energy trajectory + longest pause) + Epic 5 body
    signals (eye contact, posture, gesture).

    Starts at band 3 ("energy steady") and moves ±1 per measurable flag:
    - voice penalties: energy dropoff in the 2nd half (−1) and a pause over
      ``silence_flag_seconds`` (−1);
    - body signals: eye contact, "% frames upright" (derived from
      ``spine_angles_deg``), and gesture variance each contribute +1 when at or
      beyond their rubric target, −1 when below it (see the ``_*_delta``
      helpers).

    Band 4 unlocks only with **zero** bad signals (voice or body) **and** at
    least one strong measured body signal — a voice-only run (no ``body``, or no
    measurable body signals) therefore stays capped at 3. Missing or unmeasurable
    signals are never penalized and never block the top score; they contribute
    nothing.
    """

    penalty = 0
    bonus = 0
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

    if body is not None:
        for delta, lines in (
            _eye_contact_delta(body.eye_contact, rubric),
            _posture_delta(body.posture, rubric),
            _gesture_delta(body.gesture, rubric),
        ):
            if delta > 0:
                bonus += 1
            elif delta < 0:
                penalty += 1
            evidence.extend(lines)

    raw = 3 - penalty + bonus
    if penalty == 0 and bonus >= 1:
        score = min(raw, 4)
    else:
        score = min(raw, 3)
    score = max(1, score)
    return CompetencyScore(
        score=score,
        evidence=evidence,
        note=(
            "presence from voice (energy, pauses) + measured body signals "
            "(eye contact, posture, gesture); band 4 needs no bad signals and "
            "at least one strong measured body signal; unmeasured body signals "
            "are never penalized"
        ),
    )


def _eye_contact_delta(
    eye: EyeContactMetrics | None, rubric: Rubric
) -> tuple[int, list[str]]:
    """Eye-contact contribution: +1 at/above target, −1 below, 0 when unmeasurable."""
    if eye is None or eye.eye_contact_percent is None:
        return 0, []
    target_pct = _required(rubric.eye_contact_target, "eye_contact_target") * 100
    pct, target = eye.eye_contact_percent, _num(target_pct)
    if pct >= target_pct:
        return 1, [f"eye contact {pct:.0f}% (>= {target}% target)"]
    return -1, [f"eye contact {pct:.0f}% (< {target}% target)"]


def _posture_delta(posture: PostureMetrics | None, rubric: Rubric) -> tuple[int, list[str]]:
    """Posture contribution from "% frames upright" (spine angle ≤ tolerance).

    The band (which frames count as upright, and how many are enough) is read
    from the rubric — ``posture_angle_ok`` and ``posture_upright_frac`` — never
    hardcoded here.
    """
    if posture is None or not posture.spine_angles_deg:
        return 0, []
    ok = _required(rubric.posture_angle_ok, "posture_angle_ok")
    need = _required(rubric.posture_upright_frac, "posture_upright_frac")
    upright = sum(1 for deg in posture.spine_angles_deg if deg <= ok) / len(
        posture.spine_angles_deg
    )
    pct = upright * 100
    if upright >= need:
        return 1, [f"upright in {pct:.0f}% of frames (band <={_num(ok)} deg)"]
    return -1, [f"upright in only {pct:.0f}% of frames (band <={_num(ok)} deg)"]


def _gesture_delta(gesture: GestureMetrics | None, rubric: Rubric) -> tuple[int, list[str]]:
    """Gesture/fidget contribution: variance ≤ cap is controlled (+1), over it −1.

    ``fidget_variance_max`` ships as ``TUNE`` → ``None`` (uncalibrated): then the
    contribution is skipped with an explanatory evidence line, never a penalty.
    """
    if gesture is None or gesture.movement_variance is None:
        return 0, []
    cap = rubric.fidget_variance_max
    variance = gesture.movement_variance
    if cap is None:
        return 0, [f"gesture variance {variance:.4f} (fidget_variance_max uncalibrated; skipped)"]
    if variance <= cap:
        return 1, [f"gesture variance {variance:.4f} (<= {cap:.4f} fidget cap, controlled)"]
    return -1, [f"gesture variance {variance:.4f} (> {cap:.4f} fidget cap)"]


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
