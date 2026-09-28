"""Epic 7 / Story 41c: the persona review — a hiring manager's debrief, per answer.

This module must not be a second grader. Every competency already has a verdict and
evidence by the time it runs; the persona only says that back in a reviewer's voice.
So the model is given the scores and asked for **prose only** — never a score, never
a re-ranking, never a fact absent from the evidence or transcript. That is structural
rather than a request: a model with no vocabulary for a number cannot invent one.

What the reviewer is *forbidden* to do is read from the rubric (``persona_voice``,
``persona_rules`` — Story 41a) and passed verbatim, so the constraints live beside
the thresholds they govern instead of drifting in a string literal here. Same
reasoning makes the gate fail closed: with no rules, an authoritative narrative
would be written with nothing holding it back, so the honest answer is none.

Scope is the module's public surface: :func:`review_answer` generates, and
:func:`write_narrative` is the stage shape 41d calls and 44 presents. The wrapper
lives beside the generator because both halves of one contract belong together —
this module owns how a narrative is produced and, equally, when one is declined.
"""

from __future__ import annotations

from mockmate.llm.client import LLMClient, get_client
from mockmate.llm.grader import grade
from mockmate.models import AnswerResult, CompetencyScore, CompetencyStatus
from mockmate.scoring.rubric import Rubric, get_rubric

#: Display names for the five competencies, matching the rubric's section titles.
#: Needed because the persona must *name* the competency a sentence is about (rule
#: 5), and the contract's snake_case keys read as fields, not as rubric sections.
_COMPETENCY_LABELS = {
    "presence": "Presence / Confidence",
    "communication": "Communication Clarity",
    "technical_depth": "Technical Depth",
    "structure": "Structure / Problem-Solving",
    "ownership": "Ownership / Seniority",
}

#: The persona's completion budget: a few sentences of debrief, not a score and
#: three evidence lines. Matches the client default; the voice guidance ("no
#: filler, direct") is what keeps it short, not a tighter cap that would clip a
#: sentence mid-clause.
_PERSONA_MAX_TOKENS = 512

#: Role and *format* only. Every rule about what the review may conclude comes
#: from the rubric below, not from this string — so a rubric edit changes the
#: review without touching this module. The one thing stated here is the shape of
#: the output, including the absence of a score.
_SYSTEM_PROMPT = (
    "You are a hiring manager or principal engineer, writing your assessment of one "
    "candidate's answer as you would deliver it in a debrief to your peer. The voice and "
    "the rules governing what you may and may not say are given below; follow them "
    "exactly. Your only output is the debrief prose: a few sentences of plain text, with "
    "no markdown headings, no bullet points, no JSON, and no score of any kind. The "
    "scores already exist — they are yours to describe, never to compute, second-guess, "
    "or restate as your own verdict. Name the competency you are talking about, and "
    "ground what you say in the evidence lines or the transcript you were given."
)


def review_answer(
    result: AnswerResult, transcript: str, rubric: Rubric, client: LLMClient
) -> str | None:
    """One answer's persona narrative, or ``None``; never raises.

    Takes the already-scored :class:`AnswerResult`, so the narrative cannot be
    written from anything but what the candidate will be shown. ``None`` on every
    degradation — backend down, unusable reply, or a rubric that loaded no rules —
    because a missing narrative is visibly missing, and an unconstrained one is not.
    """
    if not rubric.persona_rules:
        return None
    raw = grade(
        client,
        _persona_prompt(result, transcript, rubric),
        system=_SYSTEM_PROMPT,
        max_tokens=_PERSONA_MAX_TOKENS,
    )
    if not isinstance(raw, str):
        return None
    narrative = raw.strip()
    return narrative or None


def _persona_prompt(result: AnswerResult, transcript: str, rubric: Rubric) -> str:
    """The user prompt: voice, rules, the graded result, then the transcript.

    Order matches ``llm/depth.py`` — constraints before the material they restrain.
    Voice and rules are interpolated verbatim, because a paraphrase of a
    faithfulness constraint is a weaker constraint.
    """
    body = ""
    if rubric.persona_voice:
        body += f"Voice: {rubric.persona_voice}\n"
    rules = "\n".join(f"- {rule}" for rule in rubric.persona_rules)
    body += f"Rules you must not break:\n{rules}\n"
    body += (
        "\nWrite the debrief from the graded result below. Describe what the evidence "
        "shows; do not add anything it does not contain.\n"
        f"{_graded_result_block(result)}\n"
        f"Candidate answer transcript:\n---\n{transcript}\n---"
    )
    return body


def _graded_result_block(result: AnswerResult) -> str:
    """The scored answer as readable prose, one line per competency.

    Renders all five, not only the scored ones: rule 4 requires the narrative to
    *say* when a competency did not apply or could not be scored, and the model has
    nothing to notice if the absent ones are dropped. States are spelled out in
    words for the same reason — "not scored" is something a debrief can say.
    """
    lines = []
    for key, label in _COMPETENCY_LABELS.items():
        lines.append(f"{label} — {_verdict(getattr(result.competencies, key))}")
        lines.extend(f"  {item}" for item in getattr(result.competencies, key).evidence)
    overall = result.overall
    if overall.full_score is not None:
        summary = f"Overall: {overall.full_score} out of 4, rated {overall.recommendation}"
        if overall.full_coverage is not None and overall.full_coverage < 1.0:
            summary += (
                f" (scored over {overall.full_coverage:.0%} of the rubric — some "
                "competencies did not apply)"
            )
        lines.append(summary)
    else:
        lines.append("Overall: not fully scored yet, so no overall rating")
    return "Graded result:\n" + "\n".join(lines)


def _verdict(competency: CompetencyScore) -> str:
    """One competency as the reviewer reads it: its number, or why it lacks one.

    The three states stay visibly distinct — "not applicable" is a settled
    judgement about the question, "not scored" an unfinished one — or a debrief
    could imply a verdict was reached when none was.
    """
    if competency.status is CompetencyStatus.SCORED:
        return f"scored {competency.score}"
    if competency.status is CompetencyStatus.NOT_APPLICABLE:
        return "not applicable"
    return "not scored"


def write_narrative(
    result: AnswerResult,
    transcript: str,
    *,
    client: LLMClient | None = None,
    rubric: Rubric | None = None,
) -> AnswerResult:
    """Pipeline stage (Story 41c): one answer's narrative, or the answer untouched.

    Pure — an updated :class:`AnswerResult` (``model_copy``) or *the same object*.
    Returning the same object on every degradation is the half that matters: the
    narrative is all this writes, so declining leaves the answer exactly as it was
    and a re-run may retry. An answer that already carries a narrative therefore
    **keeps it** when a later run cannot reach the model.

    ``client=None`` / ``rubric=None`` fall back to the cached accessors, matching
    how pipeline stages default their engines, so 41d need not thread them by hand.
    """
    if not transcript or not transcript.strip():
        return result
    narrative = review_answer(
        result, transcript, rubric or get_rubric(), client or get_client()
    )
    if narrative is None:
        return result
    return result.model_copy(update={"narrative": narrative})
