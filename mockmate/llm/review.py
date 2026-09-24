"""Epic 7 / Story 39b: LLM scoring of Structure/Problem-Solving + Ownership.

Two transcript-only content competencies (no perception signals) graded against
the rubric's **own band tables** — machine-read from ``docs/rubric.md`` by
``scoring.rubric`` (Story 39a) and injected into the prompt verbatim, so the
rubric is the source of truth for what separates a 1 from a 4, not something
invented by this module or the model. Transport stays at the
:class:`~mockmate.llm.client.LLMClient` seam (Story 38): this module builds the
prompt, calls ``complete``, and parses its own structured output — the client
never parses.

Degradation contract (the LLM is an upgrade layer, never a dependency): if
Ollama is unreachable, returns an unparseable answer, or votes a score outside
1–4, that competency stays *pending* — ``CompetencyScore(score=None, note=...)``.
These functions never raise, so orchestration around them (the ``score_content``
pipeline stage, wired in Story 39c) never loses the already-completed voice/body
analysis.

Persona review (Story 41) and the LLM-as-checker (Story 42) land later in this
module; Technical Depth is Story 40's separate module (``llm/depth.py``).
"""

from __future__ import annotations

import json

from mockmate.llm.client import LLMClient, LLMError, get_client
from mockmate.models import AnswerMeta, CompetencyScore, LLMContentScores
from mockmate.scoring.rubric import Rubric, get_rubric

#: Shared grader system prompt: bands-only, transcript-only, JSON-only reply.
#: The competency's own band table goes in the user prompt (see :func:`_band_prompt`).
_SYSTEM_PROMPT = (
    "You are a strict interview grader. Grade the candidate's answer transcript on ONE "
    "rubric competency against the 1-4 band descriptions given. Judge ONLY from the "
    "transcript and the bands. Reply with exactly one JSON object of the form "
    '{"score": 1-4, "evidence": ["<short concrete line citing the transcript>", ...]} '
    "with 1 to 3 evidence strings and score one of 1,2,3,4. No prose outside the JSON."
)

#: Band keys a competency table must carry (1–4); a partial table degrades to pending.
_BAND_KEYS = (1, 2, 3, 4)

_COMPETENCY_LABELS = {
    "structure": "Structure / Problem-Solving",
    "ownership": "Ownership / Seniority",
}


def score_structure(
    transcript: str, rubric: Rubric, client: LLMClient
) -> CompetencyScore:
    """Score Structure/Problem-Solving (STAR adherence) from the transcript."""
    return _score_competency("structure", transcript, rubric, client)


def score_ownership(
    transcript: str, rubric: Rubric, client: LLMClient
) -> CompetencyScore:
    """Score Ownership/Seniority (I-vs-we, decisions owned) from the transcript."""
    return _score_competency("ownership", transcript, rubric, client)


def score_content(
    meta: AnswerMeta,
    *,
    client: LLMClient | None = None,
    rubric: Rubric | None = None,
) -> AnswerMeta:
    """Pipeline stage (Story 39c): LLM-score one answer's content.

    Pure — returns an updated ``AnswerMeta`` (frozen, so a ``model_copy``) or the
    very same object. Needs a non-empty transcript (nothing to grade without one)
    and only writes ``llm_content`` when at least one competency *actually
    scored*: a down server / unparseable output leaves the answer untouched, so
    a later re-run of ``analyze_session`` retries. ``client=None`` → the cached
    default :func:`get_client`, mirroring how pipeline stages default
    ``whisper_model``.
    """
    if meta.transcript is None or not meta.transcript.text.strip():
        return meta
    engine = client or get_client()
    loaded = rubric or get_rubric()
    scores = LLMContentScores(
        structure=score_structure(meta.transcript.text, loaded, engine),
        ownership=score_ownership(meta.transcript.text, loaded, engine),
    )
    if scores.structure.score is None and scores.ownership.score is None:
        return meta
    return meta.model_copy(update={"llm_content": scores})


def _score_competency(
    competency: str, transcript: str, rubric: Rubric, client: LLMClient
) -> CompetencyScore:
    """One LLM call graded against the rubric's machine-read bands; never raises.

    Every failure mode degrades to a pending ``CompetencyScore`` instead of
    propagating, so the orchestration around this never loses finished work.
    """
    label = _COMPETENCY_LABELS[competency]
    signal = getattr(rubric, f"{competency}_signal")
    bands = getattr(rubric, f"{competency}_bands")
    if not all(bands.get(key) for key in _BAND_KEYS):
        return CompetencyScore(note=f"{label}: rubric bands missing; pending")
    prompt = _band_prompt(label, signal, bands, transcript)
    try:
        raw = client.complete(prompt, system=_SYSTEM_PROMPT, temperature=0.1, max_tokens=256)
    except LLMError:
        return CompetencyScore(note=f"{label}: LLM unavailable; pending")
    parsed = _parse_score_response(raw)
    if parsed is None:
        return CompetencyScore(note=f"{label}: LLM output unparseable; pending")
    score, evidence = parsed
    return CompetencyScore(
        score=score,
        evidence=evidence,
        note=f"{label}: LLM-scored against rubric bands",
    )


def _band_prompt(
    competency: str, signal: str | None, bands: dict[int, str], transcript: str
) -> str:
    """The user prompt: rubric band table (verbatim) + signals + the transcript."""
    rows = "\n".join(f"  {key}: {bands[key]}" for key in sorted(bands))
    body = f"Rubric — {competency} (score 1-4):\n{rows}"
    if signal:
        body += f"\nSignals to weigh: {signal}"
    return f"{body}\n\nCandidate answer transcript:\n---\n{transcript}\n---"


def _parse_score_response(raw: str) -> tuple[int, list[str]] | None:
    """Validate an LLM completion into ``(score, evidence)``; ``None`` if unusable.

    Tolerant to ```json fences and trailing prose: strips fences, then decodes
    the first ``{...}`` span. The score must be an integer 1–4 and evidence a
    list of strings; anything else is judged unusable (→ pending, never a crash).
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text[3:]
        if text.startswith("json"):
            text = text[4:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    score = data.get("score")
    if isinstance(score, float) and score.is_integer():
        score = int(score)
    if not isinstance(score, int) or not 1 <= score <= 4:
        return None
    evidence = data.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        return None
    if not all(isinstance(item, str) and item.strip() for item in evidence):
        return None
    return score, evidence
