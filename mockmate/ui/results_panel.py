"""Epic 2 / Story 10 + Epic 3 / Story 14b + Epic 4 / Story 21: the Results tab.

The tab has two layers now. The Story 10/14b layer is unchanged: a completed
session's summary (role, questions answered, duration, segment list) plus
playback of each recorded segment from a dropdown.

Story 21 adds the honest delivery-only picture from ``docs/rubric.md``. Once
``pipeline.analyze_session`` has written ``session.results``, the body gains a
"Delivery analysis" section — per answered question: the transcript, the voice
+ body metrics (WPM, fillers, pauses, energy · eye contact, posture, gesture),
Communication (fully scored) and Presence (full — voice + body) with their
evidence, and the three content competencies marked **pending LLM (Epic 7)**.
Story 32 lands the overall: each answer shows its rolled-up delivery score, and
the Session summary's top line shows the session-wide delivery mean ("Delivery:
X/4 (content scoring pending)"). While Whisper still runs, the section says so;
the poll ``gr.Timer`` created here and wired in ``ui/tabs.py`` repaints it until
``session.results`` fills. The timer is only *active* while analysis is pending,
so a settled Results tab stops polling.

Story 28 surfaces Epic 5's body signals beside the voice metrics: unmeasured
signals show as "not measurable this answer" (never a zero), and the Presence
score is the voice + body score Story 27 produces. ``% frames upright`` in the
posture display is derived from ``PostureMetrics.spine_angles_deg`` against the
rubric's ``posture_angle_ok`` (loaded via ``get_rubric()``) — display-only, no
stored value changes.

Formatting and view logic stay pure (``Session`` in, plain strings out) so the
empty / in-progress / running / complete branches and the ``converted``
fallback are unit-tested without a Blocks context; ``results_panel`` only
creates the components the shell wires up.
"""

from __future__ import annotations

from dataclasses import dataclass

import gradio as gr

from mockmate.interview.questions import QuestionBank
from mockmate.interview.summary import SessionSummary, format_duration, summarize
from mockmate.models import (
    AnswerMeta,
    AnswerResult,
    CompetencyScore,
    EyeContactMetrics,
    GestureMetrics,
    OverallScore,
    PostureMetrics,
    Session,
    SessionStatus,
)
from mockmate.scoring.rubric import get_rubric

EMPTY_RESULTS = (
    "No results yet — run an interview first. Per-answer scores, "
    "metrics, and the hiring-manager review will appear here."
)

PLAYBACK_PROMPT = "_Pick a recorded answer above to replay its segment._"

DELIVERY_HEADING = "## Delivery analysis"
ANALYSIS_RUNNING = (
    "_Analysis is running in the background — transcripts, voice and body "
    "metrics, and scores will appear here shortly (Whisper takes a moment)._"
)
#: Rubric 1–4 band labels (docs/rubric.md prose) — display copy, not thresholds.
SCORE_LABELS: dict[int, str] = {1: "Strong no", 2: "No / mixed", 3: "Yes", 4: "Strong yes"}
PENDING_LLM_LINE = (
    "- **Pending LLM (Epic 7):** Technical Depth · Structure · Ownership — "
    "content scoring arrives with the LLM layer."
)
#: Seconds between Results-tab repaints while analysis runs (shell wires it).
POLL_SECONDS = 2


@dataclass(frozen=True)
class ResultsPanel:
    """The Results body's components, created inside a Blocks context.

    ``outputs`` is the ordered list the shell's ``tab.select`` handler updates;
    ``playback_outputs`` is what the selector change handler populates;
    ``timer`` is the Story 21 poll clock (``tick`` is wired by the shell).
    """

    body: gr.Markdown
    selector: gr.Dropdown
    note: gr.Markdown
    audio: gr.Audio
    video: gr.Video
    timer: gr.Timer
    outputs: tuple
    playback_outputs: tuple


@dataclass(frozen=True)
class SegmentPlaybackView:
    """What one selected answer feeds the players — plain strings, no Gradio types.

    ``audio_path`` is ``None`` when the segment was not converted: the raw file
    is not standalone audio, so the audio player stays hidden and the video
    player plays the muxed raw file instead.
    """

    visible: bool
    audio_path: str | None
    video_path: str | None
    note: str


def summary_markdown(summary: SessionSummary) -> str:
    """Render a completed session's summary as Markdown (scores live below)."""
    duration = (
        "—" if summary.duration_seconds is None else format_duration(summary.duration_seconds)
    )
    lines = [
        "### Session summary",
        f"- **Role:** {summary.role}",
        f"- **Questions answered:** {summary.questions_answered}",
        f"- **Total duration:** {duration}",
    ]
    if summary.segments:
        lines.append("")
        lines.append("**Recorded answers:**")
        for i, segment in enumerate(summary.segments, start=1):
            lines.append(
                f"{i}. {segment.question_id} — {format_duration(segment.duration_seconds)}"
            )
    return "\n".join(lines)


def analysis_pending(session: Session | None) -> bool:
    """True while a completed session's voice analysis still has answers to run.

    The shell uses this to keep the poll ``gr.Timer`` active only while the
    background thread is working; once ``session.results`` is complete the next
    tick deactivates it.
    """
    return (
        session is not None
        and session.status is SessionStatus.COMPLETED
        and bool(session.answers)
        and len(session.results) < len(session.answers)
    )


def answer_analysis_markdown(
    index: int,
    meta: AnswerMeta,
    result: AnswerResult,
    *,
    bank: QuestionBank | None = None,
) -> str:
    """One answered question: scores + evidence, honest pending slots, metrics, transcript.

    Delivery-only picture per ``docs/rubric.md``: Communication and Presence are
    scored (Presence is the full voice + body score with combined evidence), the
    content competencies are one explicit pending-LLM line, and the Story 32
    rollup shows this answer's honest delivery score (or "not scored this
    answer"). Voice and body metrics sit between the scores and the transcript.
    """
    question = _question_prompt(bank, meta.question_id)
    return "\n".join(
        [
            f"### {index}. {question}",
            _competency_line("Communication Clarity", result.competencies.communication),
            _competency_line("Presence / Confidence", result.competencies.presence),
            PENDING_LLM_LINE,
            _overall_line(result.overall),
            f"- **Voice metrics:** {_metrics_line(meta)}",
            f"- **Body metrics:** {_body_metrics_line(meta)}",
            _transcript_block(meta),
        ]
    )


def analysis_markdown(
    session: Session | None,
    bank: QuestionBank | None = None,
) -> str:
    """The Delivery analysis section — running notice or per-answer breakdowns.

    Empty (``""``) when there is nothing to analyze: no session, not completed,
    or no recorded answers. Results still filling in show the running notice
    instead of a half-empty breakdown.
    """
    if session is None or session.status is not SessionStatus.COMPLETED or not session.answers:
        return ""
    if analysis_pending(session):
        return f"{DELIVERY_HEADING}\n\n{ANALYSIS_RUNNING}"
    blocks = [
        answer_analysis_markdown(index, meta, result, bank=bank)
        for index, (meta, result) in enumerate(
            zip(session.answers, session.results), start=1
        )
    ]
    return "\n\n".join([DELIVERY_HEADING, *blocks])


def results_markdown(session: Session | None, bank: QuestionBank | None = None) -> str:
    """The Results body for ``session``: summary + analysis when completed, else empty.

    Story 32 adds the session-wide delivery mean to the summary block when it is
    scored (top line, before the per-answer breakdowns). It is omitted entirely
    while analysis is pending or nothing is scored — never a premature or fake
    number.
    """
    if session is None or session.status is not SessionStatus.COMPLETED:
        return EMPTY_RESULTS
    parts = [summary_markdown(summarize(session))]
    headline = session_delivery_markdown(session.overall)
    if headline:
        parts.append(headline)
    analysis = analysis_markdown(session, bank)
    if analysis:
        parts.append(analysis)
    return "\n\n".join(parts)


def answer_choices(session: Session | None, bank: QuestionBank) -> tuple[list, object]:
    """The dropdown's ``(label, value)`` choices plus its default selection.

    One choice per recorded answer, labeled with its question prompt and
    duration when the bank still knows the question (else the bare
    ``question_id``). Returns an empty choice list when there is nothing to
    play.
    """
    if session is None or session.status is not SessionStatus.COMPLETED or not session.answers:
        return [], None
    choices: list[tuple[str, int]] = []
    for i, meta in enumerate(session.answers):
        question = _question_prompt(bank, meta.question_id)
        duration = format_duration(meta.end_ts - meta.start_ts)
        choices.append((f"{i + 1}. {question} — {duration}", i))
    return choices, 0


def playback_view(
    session: Session | None,
    index: int | None,
    bank: QuestionBank,
) -> SegmentPlaybackView:
    """Translate a selector pick into the players' next state (pure).

    ``index`` indexes ``session.answers``. A read-only session (none,
    uncompleted, empty) or an out-of-range ``index`` yields a hidden view;
    otherwise the segment's saved paths feed the players. Unconverted segments
    hide the audio player and surface their ``format_note``.
    """
    if (
        session is None
        or session.status is not SessionStatus.COMPLETED
        or not session.answers
        or index is None
        or not (0 <= index < len(session.answers))
    ):
        return SegmentPlaybackView(False, None, None, "")
    meta = session.answers[index]
    question = _question_prompt(bank, meta.question_id)
    if meta.converted:
        return SegmentPlaybackView(
            visible=True,
            audio_path=meta.audio_path,
            video_path=meta.video_path,
            note=PLAYBACK_PROMPT,
        )
    note = f"_{question} (not normalized: {meta.format_note or 'raw format kept'})_"
    return SegmentPlaybackView(
        visible=True,
        audio_path=None,
        video_path=meta.video_path,
        note=f"{note}\n\n{PLAYBACK_PROMPT}",
    )


def _question_prompt(bank: QuestionBank | None, question_id: str) -> str:
    """Short label for a question — its prompt, or the bare id if unknown/unbanked."""
    if bank is None:
        return question_id
    try:
        return bank.get(question_id).prompt
    except KeyError:
        return question_id


def session_delivery_markdown(overall: OverallScore | None) -> str:
    """The session's top-line delivery number, or ``""`` when nothing is scored.

    Display wording only — the underlying model keeps the rubric contract's
    ``recommendation`` string, but users never see "delivery-only"; they see
    "Delivery: X/4 (content scoring pending)".
    """
    if overall is None or overall.delivery_score is None:
        return ""
    return f"- **Delivery:** {_fmt_float(overall.delivery_score, 1)}/4 (content scoring pending)"


def _overall_line(overall: OverallScore) -> str:
    """One answer's Story 32 rollup line — human wording, honest when unscored."""
    if overall.delivery_score is not None:
        return (
            f"- **Overall (delivery):** {_fmt_float(overall.delivery_score, 1)}/4 "
            f"(content scoring pending)"
        )
    return "- **Overall (delivery):** not scored this answer (content scoring pending)"


def _competency_line(label: str, competency: CompetencyScore) -> str:
    """One bullet for a competency: score + rubric label, its evidence, its note."""
    head = f"- **{label}:**"
    if competency.score is None:
        return f"{head} _{competency.note or 'not scored'}_"
    scored = f"{competency.score} — {SCORE_LABELS[competency.score]}"
    if competency.note:
        scored += f" _({competency.note})_"
    evidence = "".join(f"\n  - {line}" for line in competency.evidence)
    return f"{head} {scored}{evidence}"


def _metrics_line(meta: AnswerMeta) -> str:
    """Raw voice measurements for one answer — numbers only, no judgment.

    Floats are rounded for display only (see :func:`_fmt_float`): rates to 1
    decimal (the stored WPM/filler rate already is), durations and the energy
    ratio to 2, RMS energy to 3 — raw model values are never changed.
    """
    if meta.voice is None:
        return "no voice metrics"
    parts: list[str] = []
    if meta.voice.pace is not None and meta.voice.pace.wpm is not None:
        parts.append(f"{_fmt_float(meta.voice.pace.wpm, 1)} WPM")
    if meta.voice.fillers is not None:
        filler = _counted(meta.voice.fillers.count, "filler")
        if meta.voice.fillers.rate_per_minute is not None:
            filler += f" ({_fmt_float(meta.voice.fillers.rate_per_minute, 1)}/min)"
        parts.append(filler)
    if meta.voice.pauses is not None:
        parts.append(
            f"{_counted(meta.voice.pauses.count, 'pause')} "
            f"(longest {_fmt_float(meta.voice.pauses.longest_seconds)}s)"
        )
    energy = meta.voice.pitch_energy
    if energy is not None:
        line = f"energy {_fmt_float(energy.energy_mean_rms, 3)} RMS"
        if energy.energy_half2_over_half1 is not None:
            line += f" (2nd/1st half {_fmt_float(energy.energy_half2_over_half1)})"
        parts.append(line)
    elif not meta.converted:
        parts.append("energy n/a (segment not normalized)")
    else:
        parts.append("energy n/a")
    return " · ".join(parts) if parts else "no voice metrics"


def _body_metrics_line(meta: AnswerMeta) -> str:
    """Raw Epic 5 body measurements for one answer — numbers only, no judgment.

    Mirrors :func:`_metrics_line`: unmeasurable signals show as
    "not measurable this answer" rather than a zero. A body-less analysis is
    only expected on an unconverted segment (Story 22b skip, same as
    ``energy n/a (segment not normalized)``); any other missing body keeps an
    honest "not measured" instead.
    """
    if meta.body is None:
        if meta.converted:
            return "body analysis not measured this answer"
        return "body analysis n/a (segment not normalized)"
    return " · ".join(
        [
            _eye_contact_part(meta.body.eye_contact),
            _posture_part(meta.body.posture),
            _gesture_part(meta.body.gesture),
        ]
    )


def _eye_contact_part(eye: EyeContactMetrics | None) -> str:
    """``eye contact 85% (42/54 frames)`` — percent plus the measurable frame count."""
    if eye is None or eye.eye_contact_percent is None:
        return "eye contact not measurable this answer"
    return (
        f"eye contact {_fmt_float(eye.eye_contact_percent, 0)}% "
        f"({eye.looked_frames}/{eye.measurable_frames} frames)"
    )


def _posture_part(posture: PostureMetrics | None) -> str:
    """``posture 4.2° mean (100% upright, 12 frames)`` — mean angle + upright share.

    Mean is the stored ``mean_angle_deg`` (falling back to the mean of the raw
    angles); the % upright is derived for display from ``spine_angles_deg``
    against the rubric's ``posture_angle_ok`` (loaded via :func:`get_rubric`,
    never hardcoded). No measured angles means the signal is unmeasurable, so
    the phrase says so rather than implying a zero.
    """
    if posture is None or not posture.spine_angles_deg:
        return "posture not measurable this answer"
    angles = posture.spine_angles_deg
    mean = (
        posture.mean_angle_deg
        if posture.mean_angle_deg is not None
        else sum(angles) / len(angles)
    )
    upright_share = None
    angle_ok = get_rubric().posture_angle_ok
    if angle_ok is not None:
        upright_share = sum(1 for a in angles if a <= angle_ok) / len(angles)
    line = f"posture {_fmt_float(mean, 1)}° mean"
    if upright_share is not None:
        line += f" ({_fmt_float(upright_share * 100, 0)}% upright, {len(angles)} frames)"
    else:
        line += f" ({len(angles)} frames)"
    return line


def _gesture_part(gesture: GestureMetrics | None) -> str:
    """``gesture variance 0.0200 (12 transitions)`` — the hands' fidget signal."""
    if gesture is None or gesture.movement_variance is None:
        return "gesture not measurable this answer"
    return (
        f"gesture variance {_fmt_float(gesture.movement_variance, 4)} "
        f"({gesture.measurable_transitions} transitions)"
    )


def _fmt_float(value: float, ndigits: int = 2) -> str:
    """Fixed-precision float string for display — never touches stored values.

    ``f"{value:.2f}"``-style rounding so ``1.9100000000000001`` shows as
    ``1.91`` and tiny RMS values like ``0.0143`` keep their meaning, at the
    precision each metric calls for. Trailing zeros/points are kept to match
    the rubric's documented examples ("half2/half1 1.40").
    """
    return f"{value:.{ndigits}f}"


def _transcript_block(meta: AnswerMeta) -> str:
    """The answer's transcript in a collapsible ``<details>`` block."""
    text = meta.transcript.text.strip() if meta.transcript is not None else ""
    return f"<details>\n<summary>Transcript</summary>\n\n{text or '_no transcript_'}\n</details>"


def _counted(count: int, word: str) -> str:
    """``1 pause`` / ``2 pauses`` — English in the metrics line, nothing more."""
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def to_playback_outputs(
    view: SegmentPlaybackView,
) -> tuple:
    """Translate a :class:`SegmentPlaybackView` into Gradio outputs."""
    return (
        gr.update(visible=view.visible, value=view.audio_path),
        gr.update(visible=view.visible, value=view.video_path),
        view.note,
    )


def results_panel() -> ResultsPanel:
    """Build the Results body: summary, an answer selector, the players, and the poll timer."""
    body = gr.Markdown(results_markdown(None))
    with gr.Column():
        selector = gr.Dropdown(
            choices=[],
            label="Replay a recorded answer",
            interactive=True,
        )
        note = gr.Markdown("")
        with gr.Row():
            audio = gr.Audio(type="filepath", label="Audio", visible=False)
            video = gr.Video(label="Video", visible=False)
    timer = gr.Timer(value=POLL_SECONDS, active=False)
    outputs = (body, selector, audio, video, note, timer)
    playback_outputs = (audio, video, note)
    return ResultsPanel(
        body=body,
        selector=selector,
        note=note,
        audio=audio,
        video=video,
        timer=timer,
        outputs=outputs,
        playback_outputs=playback_outputs,
    )
