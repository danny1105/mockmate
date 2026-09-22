"""Epic 2 / Story 10 + Epic 3 / Story 14b: the Results tab's summary and segment playback.

Replaces the Epic 1 "no results yet" placeholder once a session reaches
``COMPLETED``: role, questions answered, and total duration, rolled up by
``mockmate.interview.summary`` (Story 10). Story 14b adds playback of the
candidate's own recordings straight from ``session.answers`` — each segment's
``audio_path`` / ``video_path`` feed a ``gr.Audio`` / ``gr.Video`` player
selected from a dropdown. No analysis, transcription, or scoring — that is
Epics 4+.

Segments that fell back to their raw format (``AnswerMeta.converted == False``)
are handled gracefully: the raw file (audio muxed in the video track) plays in
the video player, the audio player is hidden, and the segment's ``format_note``
explains why.

Formatting and view logic are pure (``Session`` in, plain strings out) so the
empty vs. completed branches and the ``converted`` fallback are unit-tested
without a Blocks context; ``results_panel`` only creates the components the
shell wires up.
"""Epic 2 / Story 10 + Epic 3 / Story 14a: the Results tab's post-session summary.

Replaces the Epic 1 "no results yet" placeholder once a session reaches
``COMPLETED``: role, questions answered, total duration, and one row per
recorded answer, rolled up by ``mockmate.interview.summary``. Story 14a
surfaces each segment's duration in the summary. Formatting lives here
(Gradio/Markdown); the count-and-duration logic stays in the domain module.
An absent or still-in-progress session keeps the empty state — no scoring,
metrics, or review before Epics 4–7 exist. The playback players for these
segments arrive in Story 14b.

``results_markdown`` is pure (``Session`` in, string out) so the empty vs.
completed branches are unit-tested without a Blocks context; the panel
builder only creates the component the shell wires up.
"""

from __future__ import annotations

from dataclasses import dataclass

import gradio as gr

from mockmate.interview.questions import QuestionBank
from mockmate.interview.summary import SessionSummary, format_duration, summarize
from mockmate.models import Session, SessionStatus

EMPTY_RESULTS = (
    "No results yet — run an interview first. Per-answer scores, "
    "metrics, and the hiring-manager review will appear here."
)

PLAYBACK_PROMPT = "_Pick a recorded answer above to replay its segment._"


@dataclass(frozen=True)
class ResultsPanel:
    """The Results body's components, created inside a Blocks context.

    ``outputs`` is the ordered list the shell's ``tab.select`` handler updates;
    ``playback_outputs`` is what the selector change handler populates.
    """

    body: gr.Markdown
    selector: gr.Dropdown
    note: gr.Markdown
    audio: gr.Audio
    video: gr.Video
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
    """Render a completed session's summary as Markdown (no scores — Epic 6/7)."""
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


def results_markdown(session: Session | None) -> str:
    """The Results body for ``session``: summary when completed, else the empty state."""
    if session is None or session.status is not SessionStatus.COMPLETED:
        return EMPTY_RESULTS
    return summary_markdown(summarize(session))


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


def _question_prompt(bank: QuestionBank, question_id: str) -> str:
    """Short label for a question — its prompt, or the bare id if unknown."""
    try:
        return bank.get(question_id).prompt
    except KeyError:
        return question_id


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
    """Build the Results body: summary, an answer selector, and the players."""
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
    outputs = (body, selector, audio, video, note)
    playback_outputs = (audio, video, note)
    return ResultsPanel(
        body=body,
        selector=selector,
        note=note,
        audio=audio,
        video=video,
        outputs=outputs,
        playback_outputs=playback_outputs,
    )
