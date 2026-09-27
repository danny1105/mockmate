"""Epic 7 / Story 40a: the plumbing every LLM grader shares.

One call, one decode, one score check — factored out of ``llm/review.py`` (Story
39) so the graders cannot drift apart on it. The failure that motivated this:
tolerant decoding of small-model output (```` ```json ```` fences, a sentence of
prose around the object) and the rubric's 1–4 score rule are correctness rules
that must hold *identically* for every grader, or one competency silently
accepts a reply another rejects. Stories 39, 40, 41 and 42 all grade through
these three functions, so a fix here lands on all of them at once.

Scope: the transport envelope and the shared parsing only. Anything a specific
grader decides — its system prompt, what it asks for, what its evidence means,
and what its rubric bands say — stays in that grader's own module. Pure refactor
of Story 39's behaviour: :func:`~mockmate.llm.review.score_structure` and
friends return exactly what they did before.
"""

from __future__ import annotations

import json

from mockmate.llm.client import LLMClient, LLMError

#: Grading runs cold: a reproducible score matters more than a varied one.
_GRADE_TEMPERATURE = 0.1

#: Cap on one grader's completion — a score plus a few evidence lines, nothing more.
_GRADE_MAX_TOKENS = 256


def grade(
    client: LLMClient,
    prompt: str,
    *,
    system: str,
    temperature: float = _GRADE_TEMPERATURE,
    max_tokens: int = _GRADE_MAX_TOKENS,
) -> str | None:
    """Run one grading completion; ``None`` when the backend is unreachable.

    Owns the sampling options every grader shares, so the temperature is tuned
    in one place instead of per call site. Degrades ``LLMError`` to ``None``
    rather than raising: the LLM is an upgrade layer, never a dependency, and
    the caller turns ``None`` into a *pending* competency — never a crash that
    would discard finished analysis. Any other exception propagates unchanged.

    ``temperature`` / ``max_tokens`` are keyword-only and default to the shared
    grading options, so a caller that needs a different envelope (Story 41c's
    persona writes a paragraph, not a score) widens it here instead of reaching
    past this seam into ``client.complete`` — which would reintroduce exactly
    the per-call-site drift this function exists to prevent. The *reason* a
    caller overrides stays its own decision: the persona raises the token budget
    but deliberately keeps this temperature, because a narrative that must agree
    with scores it was handed has more to lose from a varied retelling than from
    a clipped one.
    """
    try:
        return client.complete(
            prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except LLMError:
        return None


def extract_json_object(raw: str) -> dict | None:
    """The first JSON *object* in an LLM completion; ``None`` when there isn't one.

    Tolerant to the shapes small models actually emit — a ```` ```json ```` fence,
    prose before or after the object, or both — and strict about the result: a
    payload that does not decode to an object (bad JSON, a bare array, a quoted
    string) is unusable, so the caller degrades to pending instead of guessing.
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
    return data if isinstance(data, dict) else None


def score_from(data: dict) -> int | None:
    """The 1–4 score in a parsed grader reply; ``None`` if absent or out of range.

    The single enforcement point of the rubric's 1–4 scale. Accepts a whole
    float for an int (``3.0`` → ``3``) because models emit both, but never
    rounds: ``2.5`` has no band, so it is unusable, not a 2.
    """
    score = data.get("score")
    if isinstance(score, float) and score.is_integer():
        score = int(score)
    if not isinstance(score, int) or not 1 <= score <= 4:
        return None
    return score
