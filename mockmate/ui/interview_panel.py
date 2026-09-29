"""Epic 2 / Story 8 + Story 9 + Epic 3 / Story 11: question-presentation UI for the Interview tab.

Replaces the Epic 1 placeholder with the first demoable interview slice:
pick a role from the :class:`~mockmate.interview.questions.QuestionBank`,
start a session (Story 7's ``start_session``), show the current question
with a per-question countdown, and move through the questions with next/skip.

Story 9 wires the state machine (``mockmate.interview.session``) onto those
handlers: starting the interview opens the first answer (``STARTED →
IN_PROGRESS``, ``started_at`` stamped), and advancing past the last question
completes the session (``IN_PROGRESS → COMPLETED``, ``completed_at`` stamped)
which swaps the card for a completion placeholder. Story 12 splits Next from
Skip on the recording front: the candidate records each answer with a webcam
component (raw webm/mp4 — ``WebcamOptions(mirror=False)``, no re-encode), and
its ``start_recording`` / ``stop_recording`` events drive
``mockmate.capture.recorder`` to hold clips against ``session.raw_clips``.
**Next stays disabled until the current question has a captured clip** — the
app will not advance past an unrecorded answer; Skip explicitly advances
without recording anything.

Epic 3 / Story 11 add a device pre-flight above the start row: the candidate
records a webcam clip and a mic clip, each is verified by
``mockmate.capture.preflight`` (frames + duration, signal above silence), and
the Start button stays disabled until both pass. The clips are never persisted
— recording and segmentation are Stories 12–13.

The one live :class:`~mockmate.models.Session` is held in memory in an
:class:`InterviewUIState`. Since Story 10 the shell (``mockmate.ui.tabs``)
creates that state and injects it into this panel *and* the Results panel,
so both tabs read the same session — single local user, so a single
in-process holder is the honest model (Epic 2 overview).

Deliberately out of scope: timestamp-relative segmentation and persistence of
the clips (Epic 3 / Story 13's ``capture/convert.py`` — Story 12 holds raw
clips in memory only), and timer auto-advance (the countdown just floors at
00:00). The post-session summary itself lives in ``mockmate.ui.results_panel``.

Flow handlers take the state object as a parameter (never a module global),
so the whole start → advance → tick sequence is unit-testable without
launching Gradio; ``interview_panel`` closes over one instance for the live
app. The shell (``mockmate.ui.tabs``) owns the ``gr.Tab`` wrapper and labels;
this module only fills the panel inside the caller's Blocks context.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import gradio as gr

from mockmate.capture.preflight import DeviceCheck, DeviceState, check_audio_path, check_video
from mockmate.capture.recorder import begin_recording, current_question_clip, end_recording
from mockmate.capture.segmenter import segment_current_answer
from mockmate.interview.questions import QuestionBank
from mockmate.interview.session import advance_answer, begin_answer, start_session
from mockmate.models import Session, SessionStatus
from mockmate.pipeline import start_background_analysis

# Per-question countdown. Presentation-only (not a scoring threshold, so not
# rubric territory); easy to make configurable later if wanted.
QUESTION_SECONDS = 120

EMPTY_PROMPT = "_Pick a role above and press **Start interview** to begin._"
EMPTY_PROGRESS = "—"
EMPTY_COUNTDOWN = "**Time left:** —"
COMPLETE_PROMPT = "### Interview complete\n\n_Start a new interview to run another._"
COMPLETE_PROGRESS = "**Interview complete**"

# Per-slot status lines (Epic 10 / Story 52a). Plain UI text — not rubric territory.
LOCKED_STATUS = "_Start the interview to answer._"
CURRENT_STATUS = "**Answering now.** Record your answer, then Next or Skip."
ANSWERED_STATUS = "**Answered.** Settled — read it back, don't re-record it."
SKIPPED_STATUS = "**Skipped.** No answer was recorded for this question."
UPCOMING_STATUS = "_Upcoming — look ahead, or record this one when you get here._"

# Device pre-flight copy (Story 11). Plain UI text — not rubric territory.
DEVICE_INSTRUCTIONS = (
    "### Device check\n\n"
    "_Before starting, verify both devices: record a short clip in each box below. "
    "The browser asks for camera and microphone permission the **first** time "
    "(choose **Allow**). If a box never produces a clip, permission was denied — "
    "re-enable it in the browser's site settings._"
)
DEVICES_READY = "**Ready to start — camera and microphone check out.**"
DEVICES_PENDING = "_Waiting: verify the camera and microphone above to enable Start._"

# Answer-recording webcam (Story 12). Plain UI copy — device-sanity, not rubric.
RECORDING_LABEL = "Answer recording — press record while answering, stop when done"


@dataclass
class InterviewUIState:
    """The one live session plus the current question's countdown, and device checks."""

    session: Session | None = None
    index: int = 0
    seconds_left: int = QUESTION_SECONDS
    camera_check: DeviceCheck = DeviceCheck(DeviceState.UNCHECKED, "not checked")
    mic_check: DeviceCheck = DeviceCheck(DeviceState.UNCHECKED, "not checked")
    recordings_root: Path | None = None


@dataclass(frozen=True)
class InterviewChrome:
    """The session-level surface above the question — plain values, no Gradio types.

    Epic 10 / Story 52a2: named for what it is. The question prompt and the two
    answer gates still live here; Story 52a3 moves both into the question's own
    tab, leaving this as progress, countdown and the role lock.
    """

    prompt: str
    progress: str
    countdown: str
    can_advance: bool
    can_skip: bool
    timer_running: bool
    can_change_role: bool


@dataclass(frozen=True)
class QuestionTabView:
    """One question tab's state — plain strings and flags, no Gradio types."""

    status: str
    is_current: bool
    can_advance: bool
    can_skip: bool


@dataclass(frozen=True)
class PreflightView:
    """Device-check status lines plus whether Start is enabled — plain strings."""

    camera_status: str
    mic_status: str
    readiness: str
    can_start: bool


def format_time(seconds: int) -> str:
    """Render ``seconds`` as ``MM:SS``; negatives clamp to ``00:00``."""
    seconds = max(0, seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def render_chrome(state: InterviewUIState, bank: QuestionBank) -> InterviewChrome:
    """Pure view of the session-level chrome — the single source of display truth.

    Story 12: ``can_advance`` (Next) is gated on a captured clip for the
    current question — the app won't advance past an unrecorded answer;
    ``can_skip`` stays open while in progress, because Skip explicitly records
    nothing.

    Story 52a2: ``can_change_role`` locks the role picker once answers are live.
    A role is the question set the session is walking, so switching it mid-run
    would silently repoint the boundary at questions this candidate never saw.
    """
    if state.session is None:
        return InterviewChrome(
            prompt=EMPTY_PROMPT,
            progress=EMPTY_PROGRESS,
            countdown=EMPTY_COUNTDOWN,
            can_advance=False,
            can_skip=False,
            timer_running=False,
            can_change_role=True,
        )
    session = state.session
    if session.status is SessionStatus.COMPLETED:
        return InterviewChrome(
            prompt=COMPLETE_PROMPT,
            progress=COMPLETE_PROGRESS,
            countdown=EMPTY_COUNTDOWN,
            can_advance=False,
            can_skip=False,
            timer_running=False,
            can_change_role=True,
        )
    question = bank.get(session.question_ids[state.index])
    total = len(session.question_ids)
    return InterviewChrome(
        prompt=(
            f"### {question.prompt}\n\n_({question.topic}, difficulty {question.difficulty}/5)_"
        ),
        progress=f"**Question {state.index + 1} of {total}**",
        countdown=f"**Time left:** {format_time(state.seconds_left)}",
        can_advance=current_question_clip(session) is not None,
        can_skip=True,
        timer_running=state.seconds_left > 0,
        can_change_role=False,
    )


def _answered_ids(session: Session) -> set[str]:
    """Question ids holding media: segmented answers plus clips not yet moved.

    Derived, never stored, so a tab's label cannot drift from the model — a
    recorded take reads as answered whether Story 13 has segmented it yet or not.
    """
    return {answer.question_id for answer in session.answers} | {
        clip.question_id for clip in session.raw_clips
    }


def render_tab(state: InterviewUIState, index: int, question_id: str) -> QuestionTabView:
    """Pure view of one question tab — its status line and its two gates.

    The tab boundary **is** the answer boundary: Story 9's boundary is
    ``session.question_ids[state.index]``, so exactly one slot is live and only
    that slot offers Next/Skip. Clicking between tabs is pure navigation, which
    is what lets the candidate read ahead without touching the state machine —
    and what keeps a settled answer from being advanced a second time.

    The live slot is tested *before* the recorded outcome, because a take that
    has not been advanced past is still the open answer: it stays live (and so
    re-takeable, and so its Next can open) until Next or Skip closes it. A slot
    only reads as answered once it is behind the boundary.

    Story 12: the live slot's ``can_advance`` is gated on a captured clip — the
    app won't advance past an unrecorded answer; ``can_skip`` stays open, because
    Skip explicitly records nothing.
    """
    session = state.session
    if session is None:
        return QuestionTabView(LOCKED_STATUS, False, False, False)
    answered = question_id in _answered_ids(session)
    if session.status is not SessionStatus.IN_PROGRESS:
        # Completed: no answer is live, so every question has been settled one
        # way or the other.
        return QuestionTabView(
            ANSWERED_STATUS if answered else SKIPPED_STATUS, False, False, False
        )
    if index == state.index:
        return QuestionTabView(
            CURRENT_STATUS,
            True,
            current_question_clip(session) is not None,
            True,
        )
    if answered:
        return QuestionTabView(ANSWERED_STATUS, False, False, False)
    if index < state.index:
        return QuestionTabView(SKIPPED_STATUS, False, False, False)
    return QuestionTabView(UPCOMING_STATUS, False, False, False)


def _status_line(label: str, check: DeviceCheck) -> str:
    """Render one device check as ``**Label:** <evidence>``."""
    return f"**{label}:** {check.message}"


def render_preflight(state: InterviewUIState) -> PreflightView:
    """Pure view of the device checks — the Start gate's single source of truth."""
    ready = state.camera_check.state is DeviceState.OK and state.mic_check.state is DeviceState.OK
    return PreflightView(
        camera_status=_status_line("Camera", state.camera_check),
        mic_status=_status_line("Mic", state.mic_check),
        readiness=DEVICES_READY if ready else DEVICES_PENDING,
        can_start=ready,
    )


def to_preflight_outputs(view: PreflightView) -> tuple:
    """Translate a :class:`PreflightView` into Gradio outputs (order = outputs list)."""
    return (
        view.camera_status,
        view.mic_status,
        view.readiness,
        gr.update(interactive=view.can_start),
    )


def start_interview(state: InterviewUIState, role: str, bank: QuestionBank) -> None:
    """Create the live session for ``role`` and open the first answer.

    Starting the interview begins the first answer (Story 7's ``start_session``
    + Story 9's ``begin_answer``): the session moves ``STARTED → IN_PROGRESS``
    and ``started_at`` is stamped. Raises ``ValueError`` for a role with no
    questions — ``start_session`` owns that guard.
    """
    state.session = start_session(role, bank)
    begin_answer(state.session)
    state.index = 0
    state.seconds_left = QUESTION_SECONDS


def advance_question(
    state: InterviewUIState,
    tab_index: int,
    *,
    on_complete: Callable[[Session], None] | None = None,
) -> None:
    """Finish the current answer: open the next question or complete the session.

    ``tab_index`` is the tab whose Next/Skip was clicked. The tab boundary **is**
    the answer boundary, so a click on any other tab is navigation and not an
    answer boundary: it is ignored, which is what makes a settled take safe to
    re-read and keeps a stray click from advancing the session.

    Calls Story 9's ``advance_answer`` — an in-progress session either moves
    its logical boundary to the next question or transitions to ``COMPLETED``
    when it was the last one. Next and Skip are identical here; the recording
    behaviour in Epic 3 tells them apart on the recording front.

    Epic 3 / Story 13: advancing is the answer boundary, so the current
    question's clip (if any) is segmented first — converted to ``.wav``+``.mp4``
    and appended to ``session.answers`` via ``capture.segmenter``. The re-encode
    runs synchronously in the click handler (a short local clip takes ~1s on
    M2).

    Epic 4 / Story 21: when this transition completes the session, ``on_complete``
    is called with it — the app wires ``pipeline.start_background_analysis`` so
    Whisper analysis begins off the UI thread. ``None`` (unit tests) does
    nothing, keeping the completion path hermetic.

    No-op unless a session is in progress (never raises — the state machine's
    errors surface only in domain-level misuse, unit-tested in ``session.py``).
    """
    session = state.session
    if session is None or session.status is not SessionStatus.IN_PROGRESS:
        return
    if tab_index != state.index:
        return
    segment_current_answer(session, root=state.recordings_root)
    advance_answer(session)
    if session.status is SessionStatus.COMPLETED and on_complete is not None:
        on_complete(session)
    if session.status is SessionStatus.IN_PROGRESS:
        state.index += 1
        state.seconds_left = QUESTION_SECONDS


def tick(state: InterviewUIState) -> None:
    """Consume one countdown second; floor at 0 (no auto-advance — Story 9)."""
    if state.session is None or state.seconds_left <= 0:
        return
    state.seconds_left -= 1


def to_chrome_outputs(view: InterviewChrome) -> tuple:
    """Translate a chrome view into Gradio outputs (order = the chrome list)."""
    return (
        view.prompt,
        view.progress,
        view.countdown,
        gr.update(interactive=view.can_advance),
        gr.update(interactive=view.can_skip),
        gr.Timer(active=view.timer_running),
        gr.update(interactive=view.can_change_role),
    )


def interview_panel(state: InterviewUIState) -> None:
    """Fill the Interview tab: role picker, start, question card, timer, next/skip.

    ``state`` is the shell's shared :class:`InterviewUIState` (Story 10) — the
    same instance the Results tab reads. Must be called inside a ``gr.Blocks``
    context (the shell's ``gr.Tab``).
    """
    bank = QuestionBank.load_from_dir()
    initial = render_chrome(state, bank)
    preflight = render_preflight(state)
    roles = bank.roles()

    with gr.Column():
        gr.Markdown(DEVICE_INSTRUCTIONS)
        with gr.Row():
            camera = gr.Video(
                sources=["webcam"],
                include_audio=True,
                label="Camera check — record 2–3 seconds",
            )
            mic = gr.Audio(
                sources=["microphone"],
                type="filepath",
                format="wav",
                label="Mic check — record, then play it back",
            )
        camera_status = gr.Markdown(preflight.camera_status)
        mic_status = gr.Markdown(preflight.mic_status)
        readiness = gr.Markdown(preflight.readiness)

    with gr.Row():
        role_picker = gr.Dropdown(
            choices=roles,
            value=roles[0],
            label="Role",
        )
        start_button = gr.Button(
            "Start interview",
            variant="primary",
            interactive=preflight.can_start,
        )

    question_card = gr.Markdown(initial.prompt)
    progress = gr.Markdown(initial.progress)
    countdown = gr.Markdown(initial.countdown)

    answer_recorder = gr.Video(
        sources=["webcam"],
        include_audio=True,
        webcam_options=gr.WebcamOptions(mirror=False),
        label=RECORDING_LABEL,
    )

    with gr.Row():
        skip_button = gr.Button("Skip", interactive=initial.can_skip)
        next_button = gr.Button("Next", variant="primary", interactive=initial.can_advance)

    countdown_timer = gr.Timer(value=1, active=initial.timer_running)

    chrome_outputs = [
        question_card, progress, countdown, next_button, skip_button,
        countdown_timer, role_picker,
    ]
    preflight_outputs = [camera_status, mic_status, readiness, start_button]

    def on_camera_stop(path: str | None) -> tuple:
        state.camera_check = check_video(path)
        return to_preflight_outputs(render_preflight(state))

    def on_mic_change(path: str | None) -> tuple:
        state.mic_check = check_audio_path(path)
        return to_preflight_outputs(render_preflight(state))

    def on_start(role: str | None) -> tuple:
        if role is not None:
            start_interview(state, role, bank)
        return to_chrome_outputs(render_chrome(state, bank))

    def on_advance() -> tuple:
        # Story 21: completing the session kicks voice analysis onto a
        # background thread — the Results tab polls until it finishes.
        advance_question(state, state.index, on_complete=start_background_analysis)
        return to_chrome_outputs(render_chrome(state, bank))

    def on_tick() -> tuple:
        tick(state)
        return to_chrome_outputs(render_chrome(state, bank))

    def on_recording_started() -> None:
        """Anchor the webcam recorder to the current boundary (Story 12).

        No-op outside an in-progress session (e.g. the recorder used before
        Start or after completion) — ``begin_recording`` will still reject
        misuse with :class:`RecordingError`.
        """
        if state.session is not None and state.session.status is SessionStatus.IN_PROGRESS:
            begin_recording(state.session)

    def on_recording_stopped(path: str | None) -> tuple:
        """Hold the finished clip against its boundary, then re-render.

        ``end_recording`` upserts on retake; a fresh clip re-enables Next via
        the gated ``render`` below. No advance happens here — Next/Skip own it.
        """
        if path and state.session is not None and state.session.recording_question_id is not None:
            end_recording(state.session, path)
        return to_chrome_outputs(render_chrome(state, bank))

    camera.stop_recording(on_camera_stop, inputs=camera, outputs=preflight_outputs)
    mic.change(on_mic_change, inputs=mic, outputs=preflight_outputs)
    start_button.click(on_start, inputs=role_picker, outputs=chrome_outputs)
    next_button.click(on_advance, inputs=None, outputs=chrome_outputs)
    skip_button.click(on_advance, inputs=None, outputs=chrome_outputs)
    countdown_timer.tick(on_tick, inputs=None, outputs=chrome_outputs)
    answer_recorder.start_recording(on_recording_started, inputs=None, outputs=None)
    answer_recorder.stop_recording(
        on_recording_stopped, inputs=answer_recorder, outputs=chrome_outputs
    )
