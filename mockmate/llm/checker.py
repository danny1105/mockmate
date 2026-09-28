"""Epic 7 / Story 42b: the LLM-as-checker — an independent re-score, nothing more.

Story 42 calibrates the pipeline's own scoring: re-grade the SAME transcript
against the rubric's own band tables WITHOUT any of the pipeline's answer, diff
the two reads, and record where they diverge in ``AnswerResult.checker``.

Independence is structural rather than a request: the checker is fed the
transcript plus one competency's rubric band table (machine-read by
``scoring/rubric``, injected verbatim) and nothing else — no pipeline scores, no
evidence lines, no ``reference_points``. An unconstrained Technical Depth read is
then genuinely different from Story 40's coverage-anchored grade, and the diff
between them is exactly the calibration signal this layer exists to surface.

Diagnostic by construction: verdicts land on ``AnswerResult.checker`` (a
:class:`~mockmate.models.CheckerReport`) and never touch the authoritative
``competencies``/``overall``. Presence is excluded — the rubric feeds it
perception signals only, so a transcript-only LLM would flag their absence as
divergence on every answer. Only competencies the pipeline actually SCORED are
re-graded; PENDING and NOT_APPLICABLE are skipped, because there is no
authoritative verdict to diff against.

Degradation contract (shared with every LLM stage): dead backend, unparseable
reply, a score outside 1-4, or a missing rubric band table all leave that
competency un-rechecked; a checker that re-graded nothing returns ``None``, and
nothing here raises. The transport envelope and the shared parsing live in
:mod:`mockmate.llm.grader`; this module owns its prompt and its evidence rule.
The pipeline-stage wrapper :func:`write_checkers` lives beside the generator,
so this module owns how a report is produced and, equally, when one is declined.
"""

from __future__ import annotations

from mockmate.llm.client import LLMClient, get_client
from mockmate.llm.grader import extract_json_object, grade, score_from
from mockmate.models import (
    AnswerResult,
    CheckerReport,
    CompetencyCheck,
    CompetencyStatus,
)
from mockmate.scoring.rubric import Rubric, get_rubric

#: The competencies the checker re-grades. Presence is deliberately absent — see
#: the module docstring: the rubric feeds it perception signals only, so a
#: transcript-only grader cannot see them and its diff would measure absence.
_CHECKED_KEYS: tuple[str, ...] = (
    "communication",
    "technical_depth",
    "structure",
    "ownership",
)

#: Display names for the re-graded competencies, matching the rubric sections.
_COMPETENCY_LABELS = {
    "communication": "Communication Clarity",
    "technical_depth": "Technical Depth",
    "structure": "Structure / Problem-Solving",
    "ownership": "Ownership / Seniority",
}

#: Band keys a competency table must carry (1–4); a partial table goes unchecked.
_BAND_KEYS = (1, 2, 3, 4)

#: System prompt. Explicitly independent, and told nothing about any other
#: grading — the checker does not know its verdict will be diffed. The "JSON
#: object" phrase is the key tests/conftest.py (ISSUE-7) serves a canned verdict
#: on, so an offline run exercises the same parse path a live one would,
#: success-path rather than degradation-path.
_SYSTEM_PROMPT = (
    "You are a strict, independent interview grader. Grade ONE rubric competency "
    "of the candidate's answer transcript against the 1-4 band descriptions "
    "given. Judge ONLY from the transcript and the bands. Reply with exactly one "
    "JSON object of the form "
    '{"score": 1-4, "evidence": ["<short concrete line citing the transcript>", ...]} '
    "with 1 to 3 evidence strings and score one of 1,2,3,4. No prose outside the JSON."
)


def check_answer(
    result: AnswerResult, transcript: str, rubric: Rubric, client: LLMClient
) -> CheckerReport | None:
    """One answer's independent re-scores + their diff; ``None`` when none re-graded.

    Pure and never raises. Re-grades each competency in ``_CHECKED_KEYS`` that the
    pipeline actually SCORED — one independent LLM call per competency, fed only
    the transcript and the rubric's own band table — and returns a
    :class:`~mockmate.models.CheckerReport` whose checks carry both verdicts and
    the signed ``diff``. The authoritative scores are only *read*; nothing here
    writes to the result.

    ``None`` on every degradation — backend down, unusable reply, missing band
    table, or nothing checkable — because "no calibration data" is the honest
    value, and the 42b caller maps it to "result untouched".
    """
    checks: list[CompetencyCheck] = []
    for key in _CHECKED_KEYS:
        competency = getattr(result.competencies, key)
        if competency.status is not CompetencyStatus.SCORED or competency.score is None:
            continue
        check = _check_competency(key, competency.score, transcript, rubric, client)
        if check is not None:
            checks.append(check)
    if not checks:
        return None
    return CheckerReport(checks=checks)


def _check_competency(
    competency: str,
    authoritative: int,
    transcript: str,
    rubric: Rubric,
    client: LLMClient,
) -> CompetencyCheck | None:
    """One independent re-grade plus its diff; ``None`` when the verdict degraded.

    Mirrors ``review._score_competency``'s shape (bands → prompt → grade →
    parse) because both grade against the rubric's band tables; the difference is
    what is *not* in the prompt — no pipeline scores, no evidence, no reference
    points. A degraded verdict never reaches the report.
    """
    label = _COMPETENCY_LABELS[competency]
    bands = getattr(rubric, f"{competency}_bands")
    if not all(bands.get(key) for key in _BAND_KEYS):
        return None
    prompt = _prompt(label, getattr(rubric, f"{competency}_signal"), bands, transcript)
    raw = grade(client, prompt, system=_SYSTEM_PROMPT)
    parsed = _parse_response(raw) if raw is not None else None
    if parsed is None:
        return None
    checker_score, evidence = parsed
    diff = checker_score - authoritative
    agree = diff == 0
    note = (
        None
        if agree
        else f"{label}: LLM reads {checker_score} vs pipeline {authoritative} (Δ{diff:+d})"
    )
    return CompetencyCheck(
        competency=competency,
        label=label,
        authoritative_score=authoritative,
        checker_score=checker_score,
        diff=diff,
        agree=agree,
        checker_evidence=evidence,
        note=note,
    )


def _prompt(
    competency: str, signal: str | None, bands: dict[int, str], transcript: str
) -> str:
    """The user prompt: the rubric's band table (verbatim), then the transcript.

    Same shape as ``review._band_prompt`` / ``depth._coverage_prompt`` — bands
    before material — but deliberately carries nothing more: no scores, no
    evidence, no reference points. Whatever this prompt does not contain is the
    checker's independence.
    """
    rows = "\n".join(f"  {key}: {bands[key]}" for key in sorted(bands))
    body = f"Rubric — {competency} (score 1-4):\n{rows}"
    if signal:
        body += f"\nSignals to weigh: {signal}"
    return f"{body}\n\nCandidate answer transcript:\n---\n{transcript}\n---"


def _parse_response(raw: str) -> tuple[int, list[str]] | None:
    """Validate a checker completion into ``(score, evidence)``; ``None`` if unusable.

    The JSON envelope and the 1–4 score rule come from :mod:`mockmate.llm.grader`
    (shared with every grader, so tolerance can't drift between them); the
    evidence half stays here because an independent verdict with nothing citing
    the transcript is unusable.
    """
    data = extract_json_object(raw)
    if data is None:
        return None
    score = score_from(data)
    if score is None:
        return None
    evidence = data.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        return None
    if not all(isinstance(item, str) and item.strip() for item in evidence):
        return None
    return score, evidence


def write_checkers(
    result: AnswerResult,
    transcript: str,
    *,
    client: LLMClient | None = None,
    rubric: Rubric | None = None,
) -> AnswerResult:
    """Pipeline stage (Story 42c): one answer's checker report, or the answer untouched.

    Pure — an updated :class:`AnswerResult` (``model_copy``) or *the same object*.
    Returning the same object on every degradation is the half that matters: the
    report is all this writes, so declining leaves the answer exactly as it was and
    a re-run may retry. An answer that already carries a report therefore **keeps
    it** when a later run cannot reach the model.

    ``client=None`` / ``rubric=None`` fall back to the cached accessors, matching
    how pipeline stages default their engines.
    """
    if not transcript or not transcript.strip():
        return result
    report = check_answer(result, transcript, rubric or get_rubric(), client or get_client())
    if report is None:
        return result
    return result.model_copy(update={"checker": report})
