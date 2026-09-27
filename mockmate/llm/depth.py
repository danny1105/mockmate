"""Epic 7 / Story 40b: reference-anchored Technical Depth grading.

Grade depth by **coverage of the question's own ``reference_points``**, never by
the model's own domain knowledge. A local 7–14B model asked to judge whether an
answer is "technically deep" grades itself: it brings its own ideas about what a
senior answer should contain, rewards a confident-sounding answer that misses
what was actually asked, and punishes an answer that covers the ground in
different words. Anchoring the grade to a fixed, author-written list removes the
model from that judgement — it can only report *which of these points the answer
made*, and the rubric's bands (machine-read from ``docs/rubric.md``) decide what
that coverage is worth. The system prompt therefore forbids the opposite failure
too: a point the answer omits is **missing even when the answer is factually
correct and says something else just as good**.

A question with no ``reference_points`` — behavioral, in practice — has nothing
to be covered against, so it gets ``score=None`` and a "not applicable" note
with **no LLM call at all**; a fabricated number there would be worse than none.
Those questions are graded on Structure/Ownership (Story 39) instead.

Unlike Story 39, the evidence is not the model's prose: it is generated here from
the point numbers the model attributed, one line per point, quoting the question
bank verbatim — so no evidence line can be something the model invented.

Degradation contract, identical to Story 39: a missing rubric section, an
unreachable Ollama, or an unusable reply leaves the competency *pending*
(``CompetencyScore(score=None, note=...)``). Nothing here raises, so the
orchestration around it never loses finished analysis. Wiring into
``LLMContentScores`` and the pipeline is Story 40c (``score_depth``).
"""

from __future__ import annotations

from mockmate.interview.questions import QuestionBank, get_question_bank
from mockmate.llm.client import LLMClient, get_client
from mockmate.llm.grader import extract_json_object, grade, score_from
from mockmate.models import (
    AnswerMeta,
    CompetencyScore,
    CompetencyStatus,
    LLMContentScores,
    Question,
)
from mockmate.scoring.rubric import Rubric, get_rubric

#: Display name for notes, matching the rubric's section title.
_LABEL = "Technical Depth"

#: Band keys the competency's table must carry; a partial table degrades to pending.
_BAND_KEYS = (1, 2, 3, 4)

#: Depth's own system prompt. The first paragraph is the story's whole point:
#: coverage of the given points, in both directions. No free-form evidence is
#: requested, so the model has nothing to narrate and nothing to invent.
_SYSTEM_PROMPT = (
    "You are a strict interview grader. You grade ONE rubric competency (Technical "
    "Depth) by checking whether the candidate's answer COVERS the numbered reference "
    "points you are given. Rules: a reference point the answer does not cover is "
    "MISSING, even if the answer is factually correct and says something else just as "
    "good; do not reward or penalise technical content that is not on the list; never "
    "use your own knowledge of the domain to credit a point the answer did not make. "
    "Reply with exactly one JSON object of the form "
    '{"score": 1-4, "covered": [<point numbers>], "missed": [<point numbers>]} where '
    "every point number you were given appears in exactly one of the two lists, and "
    "score one of 1,2,3,4. No prose outside the JSON."
)


def grade_technical_depth(
    transcript: str, question: Question, rubric: Rubric, client: LLMClient
) -> CompetencyScore:
    """Score Technical Depth by coverage of ``question.reference_points``; never raises.

    Takes the ``Question`` itself (not an id) so the anchoring material is an
    explicit input and the caller owns the question-bank lookup. A question with
    no reference points returns the "not applicable" note without calling the
    model; every other failure — no rubric bands, unreachable backend, unusable
    reply — degrades to a pending ``CompetencyScore``.
    """
    if not question.reference_points:
        return _not_applicable(question)
    bands = rubric.technical_depth_bands
    if not all(bands.get(key) for key in _BAND_KEYS):
        return CompetencyScore(note=f"{_LABEL}: rubric bands missing; pending")
    raw = grade(client, _coverage_prompt(question, rubric, transcript), system=_SYSTEM_PROMPT)
    if raw is None:
        return CompetencyScore(note=f"{_LABEL}: LLM unavailable; pending")
    data = extract_json_object(raw)
    score = score_from(data) if data is not None else None
    if score is None:
        return CompetencyScore(note=f"{_LABEL}: LLM output unparseable; pending")
    covered, missed = _attribution(data, len(question.reference_points))
    if not covered and not missed:
        return CompetencyScore(note=f"{_LABEL}: LLM output unparseable; pending")
    return CompetencyScore(
        score=score,
        evidence=_coverage_evidence(covered, missed, question.reference_points),
        note=_note(covered, missed, question),
    )


def _coverage_prompt(question: Question, rubric: Rubric, transcript: str) -> str:
    """The user prompt: rubric bands verbatim, then the anchored reference points.

    Order is deliberate — the bands and the coverage rule come first, so the
    model reads "how to grade, and what counts" before it reads the material.
    The points are numbered because the reply attributes numbers, which is what
    lets the evidence be regenerated from the question bank rather than trusted
    from the model.
    """
    bands = rubric.technical_depth_bands
    rows = "\n".join(f"  {key}: {bands[key]}" for key in sorted(bands))
    body = f"Rubric — {_LABEL} (score 1-4):\n{rows}"
    if rubric.technical_depth_signal:
        body += f"\nSignals the bands weigh: {rubric.technical_depth_signal}"
    points = "\n".join(
        f"  [{index}] {point}"
        for index, point in enumerate(question.reference_points, start=1)
    )
    body += (
        "\nGrade by how much of the numbered reference list the answer covers, using the "
        "bands above. A point the answer does not make counts as missed.\n"
        f"Question: {question.prompt}\n"
        f"Reference points:\n{points}"
    )
    if question.depth_notes:
        body += f"\nWhat separates a senior answer here: {question.depth_notes}"
    return f"{body}\n\nCandidate answer transcript:\n---\n{transcript}\n---"


def _attribution(data: dict, total: int) -> tuple[list[int], list[int]]:
    """The covered / missed point numbers the model attributed, as valid indices.

    A point in both lists is taken as covered — a model that contradicts itself
    about a point it *did* make is not a reason to call it missing. ``total``
    bounds the indices to the points actually offered.
    """
    covered = _point_numbers(data.get("covered"), total)
    missed = [point for point in _point_numbers(data.get("missed"), total) if point not in covered]
    return covered, missed


def _point_numbers(raw: object, total: int) -> list[int]:
    """One entry read as a plain 1-based point number, in range; junk dropped.

    Dedupes by first appearance, so the evidence follows the model's own order.
    """
    if not isinstance(raw, list):
        return []
    numbers = [
        item
        for item in raw
        if isinstance(item, int) and not isinstance(item, bool) and 1 <= item <= total
    ]
    return list(dict.fromkeys(numbers))


def _coverage_evidence(covered: list[int], missed: list[int], points: list[str]) -> list[str]:
    """One evidence line per attributed point, quoting the question bank.

    Generated here rather than taken from the model, so every line is a
    reference point the answer did or did not make — never a claim the model
    invented. Covered first (what landed), then missed (the gap), each numbered
    so the report and the later persona review (Story 41) can point back at the
    exact point.
    """
    return [f"covered [{index}]: {points[index - 1]}" for index in covered] + [
        f"missed [{index}]: {points[index - 1]}" for index in missed
    ]


def _note(covered: list[int], missed: list[int], question: Question) -> str:
    """How the score was reached — including any incomplete attribution.

    An incomplete partition goes in the *note*, never in the evidence: it is a
    caveat about the grader's confidence, not something the candidate said. A
    model that placed 3 of 5 points still gave a usable verdict, and the caveat
    is what makes that visible to Story 42's calibration later.
    """
    total = len(question.reference_points)
    placed = len(covered) + len(missed)
    detail = (
        f"LLM coverage of {total} reference points"
        if placed == total
        else f"LLM coverage of {placed} of {total} reference points (partial attribution)"
    )
    return f"{_LABEL}: {detail} from the question bank"


def _not_applicable(question: Question) -> CompetencyScore:
    """The final, honest answer for a question with no reference points.

    Not pending: nothing about it can change, so a re-run must not retry it.
    ``score`` stays ``None`` — the point is that this question is graded on
    Structure/Ownership instead, and a number here would be fabricated.
    """
    return CompetencyScore(
        status=CompetencyStatus.NOT_APPLICABLE,
        note=(
            f"{_LABEL}: not applicable — {question.topic} question has no reference "
            "points to cover; graded on structure/ownership instead"
        ),
    )


def score_depth(
    meta: AnswerMeta,
    *,
    client: LLMClient | None = None,
    rubric: Rubric | None = None,
    bank: QuestionBank | None = None,
) -> AnswerMeta:
    """Pipeline stage (Story 40c): reference-anchor one answer's Technical Depth.

    Pure — returns an updated ``AnswerMeta`` (frozen, so a ``model_copy``) or the
    very same object. Resolves ``meta.question_id`` through the bank, so an
    answer whose question is not in the bank is left alone rather than guessed
    at: without the reference points there is nothing to anchor to, and an
    unresolvable id is a data problem, not a pending grade.

    Writes ``llm_content.technical_depth`` whenever the verdict is *final* —
    scored, or "not applicable" — and leaves the answer untouched when the
    grader went pending, so re-running ``analyze_session`` retries it. Finality
    is decided from the *question*, not from the verdict's text: a question with
    no reference points can only ever be "not applicable", so a re-run must not
    call the model again, while a ``score=None`` on a question that *does* have
    points can only be pending. Mirrors
    :func:`mockmate.llm.review.score_content`. ``client=None`` /
    ``rubric=None`` fall back to the cached :func:`get_client` /
    :func:`get_rubric`, matching how pipeline stages default their engines.
    """
    if meta.transcript is None or not meta.transcript.text.strip():
        return meta
    try:
        question = (bank or get_question_bank()).get(meta.question_id)
    except KeyError:
        return meta
    verdict = grade_technical_depth(
        meta.transcript.text, question, rubric or get_rubric(), client or get_client()
    )
    if verdict.status is CompetencyStatus.PENDING:
        return meta  # pending: leave the field absent so a re-run retries
    existing = meta.llm_content or LLMContentScores()
    return meta.model_copy(
        update={"llm_content": existing.model_copy(update={"technical_depth": verdict})}
    )

