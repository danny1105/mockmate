"""Epic 2 / Story 8: question-presentation UI for the Interview tab.

Replaces the Epic 1 placeholder with the first demoable interview slice:
pick a role from the :class:`~mockmate.interview.questions.QuestionBank`,
start a session (Story 7's ``start_session``), show the current question
with a per-question countdown, and move through the questions with next/skip.

The one live :class:`~mockmate.models.Session` is held in memory in an
:class:`InterviewUIState` owned by ``interview_panel()`` — single local user,
so a single in-process holder is the honest model (Epic 2 overview).

Deliberately out of scope (Story 9 / Epic 3): state-machine transitions and
completion, answer-boundary recording, timer auto-advance. Handlers here only
advance the *displayed* question; the countdown stops at 00:00, and next/skip
behave identically until Story 9 gives them distinct recording effects.

Flow handlers take the state object as a parameter (never a module global),
so the whole start → advance → tick sequence is unit-testable without
launching Gradio; ``interview_panel`` closes over one instance for the live
app. The shell (``mockmate.ui.tabs``) owns the ``gr.Tab`` wrapper and labels;
this module only fills the panel inside the caller's Blocks context.
"""

from __future__ import annotations

from dataclasses import dataclass

import gradio as gr

from mockmate.interview.questions import QuestionBank
from mockmate.interview.session import start_session
from mockmate.models import Session

# Per-question countdown. Presentation-only (not a scoring threshold, so not
# rubric territory); easy to make configurable later if wanted.
QUESTION_SECONDS = 120

EMPTY_PROMPT = "_Pick a role above and press **Start interview** to begin._"
EMPTY_PROGRESS = "—"
EMPTY_COUNTDOWN = "**Time left:** —"


@dataclass
class InterviewUIState:
    """The one live session plus the current question's countdown."""

    session: Session | None = None
    index: int = 0
    seconds_left: int = QUESTION_SECONDS


@dataclass(frozen=True)
class QuestionView:
    """Everything the question card shows — plain strings, no Gradio types."""

    prompt: str
    progress: str
    countdown: str
    can_advance: bool
    timer_running: bool


def format_time(seconds: int) -> str:
    """Render ``seconds`` as ``MM:SS``; negatives clamp to ``00:00``."""
    seconds = max(0, seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def render(state: InterviewUIState, bank: QuestionBank) -> QuestionView:
    """Pure view of the current state — the single source of display truth."""
    if state.session is None:
        return QuestionView(
            prompt=EMPTY_PROMPT,
            progress=EMPTY_PROGRESS,
            countdown=EMPTY_COUNTDOWN,
            can_advance=False,
            timer_running=False,
        )
    question = bank.get(state.session.question_ids[state.index])
    total = len(state.session.question_ids)
    return QuestionView(
        prompt=(
            f"### {question.prompt}\n\n_({question.topic}, difficulty {question.difficulty}/5)_"
        ),
        progress=f"**Question {state.index + 1} of {total}**",
        countdown=f"**Time left:** {format_time(state.seconds_left)}",
        can_advance=state.index < total - 1,
        timer_running=state.seconds_left > 0,
    )


def start_interview(state: InterviewUIState, role: str, bank: QuestionBank) -> None:
    """Create the live session for ``role`` (Story 7) and reset card + timer.

    Raises ``ValueError`` for a role with no questions — ``start_session``
    owns that guard. Status stays ``STARTED``: Story 9 owns transitions.
    """
    state.session = start_session(role, bank)
    state.index = 0
    state.seconds_left = QUESTION_SECONDS


def advance_question(state: InterviewUIState) -> None:
    """Move the display to the next question; clamp on the last one.

    No completion, no status change, no recording — Story 9 owns those.
    """
    if state.session is None:
        return
    if state.index < len(state.session.question_ids) - 1:
        state.index += 1
        state.seconds_left = QUESTION_SECONDS


def tick(state: InterviewUIState) -> None:
    """Consume one countdown second; floor at 0 (no auto-advance — Story 9)."""
    if state.session is None or state.seconds_left <= 0:
        return
    state.seconds_left -= 1


def to_outputs(view: QuestionView) -> tuple:
    """Translate a plain view into Gradio outputs (order = outputs list)."""
    return (
        view.prompt,
        view.progress,
        view.countdown,
        gr.update(interactive=view.can_advance),
        gr.update(interactive=view.can_advance),
        gr.Timer(active=view.timer_running),
    )


def interview_panel() -> None:
    """Fill the Interview tab: role picker, start, question card, timer, next/skip.

    Must be called inside a ``gr.Blocks`` context (the shell's ``gr.Tab``).
    """
    bank = QuestionBank.load_from_dir()
    state = InterviewUIState()
    initial = render(state, bank)
    roles = bank.roles()

    with gr.Row():
        role_picker = gr.Dropdown(
            choices=roles,
            value=roles[0],
            label="Role",
        )
        start_button = gr.Button("Start interview", variant="primary")

    question_card = gr.Markdown(initial.prompt)
    progress = gr.Markdown(initial.progress)
    countdown = gr.Markdown(initial.countdown)

    with gr.Row():
        skip_button = gr.Button("Skip", interactive=initial.can_advance)
        next_button = gr.Button("Next", variant="primary", interactive=initial.can_advance)

    countdown_timer = gr.Timer(value=1, active=initial.timer_running)

    outputs = [question_card, progress, countdown, next_button, skip_button, countdown_timer]

    def on_start(role: str | None) -> tuple:
        if role is not None:
            start_interview(state, role, bank)
        return to_outputs(render(state, bank))

    def on_advance() -> tuple:
        advance_question(state)
        return to_outputs(render(state, bank))

    def on_tick() -> tuple:
        tick(state)
        return to_outputs(render(state, bank))

    start_button.click(on_start, inputs=role_picker, outputs=outputs)
    next_button.click(on_advance, inputs=None, outputs=outputs)
    skip_button.click(on_advance, inputs=None, outputs=outputs)
    countdown_timer.tick(on_tick, inputs=None, outputs=outputs)
