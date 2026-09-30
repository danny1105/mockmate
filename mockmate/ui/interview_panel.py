"""Epic 2 / Story 8 + Story 9 + Epic 3 / Story 11: question-presentation UI for the Interview tab.

Replaces the Epic 1 placeholder with the first demoable interview slice:
pick a role from the :class:`~mockmate.interview.questions.QuestionBank`,
start a session (Story 7's ``start_session``), show the current question
with a per-question countdown, and move through the questions with next/skip.

Story 9 wires the state machine (``mockmate.interview.session``) onto those
handlers: starting the interview opens the first answer (``STARTED →
IN_PROGRESS``, ``started_at`` stamped), and advancing past the last question
completes the session (``IN_PROGRESS → COMPLETED``, ``completed_at`` stamped)
which swaps the chrome for a completion placeholder. Story 12 splits Next from
Skip on the recording front: the candidate records each answer with a webcam
component (raw webm/mp4 — ``WebcamOptions(mirror=False)``, no re-encode), and
its ``start_recording`` / ``stop_recording`` events drive
``mockmate.capture.recorder`` to hold clips against ``session.raw_clips``.
**Next stays disabled until the current question has a captured clip** — the
app will not advance past an unrecorded answer; Skip explicitly advances
without recording anything.

Epic 10 / Story 52a replaces the single question card with **one tab per
question** of the selected role, so the whole interview is visible at once and
the candidate can look ahead (:func:`render_tab` says which slot is live, which
are settled, and which are still upcoming). Navigation and the answer boundary
are deliberately the same thing: **clicking a tab is pure navigation and never
re-anchors the session** — only Next/Skip *in the live slot* call
:func:`advance_question`, which stays the one place that segments the answer and
moves the state machine. Nothing under ``capture/`` changes: each answer is
still the same per-answer :class:`~mockmate.models.RawClip` → segment the
pipeline already consumes. Story 52b moves the recorder itself into the slots;
this story keeps the single recorder in the chrome.

Gradio builds components once, but the question set is only known once a role
is picked, so there is **one tab group per role**, hidden until it is previewed
or started, rather than one group rebuilt per start. A group holds exactly its
own role's questions, so a slot is never a phantom.

Slot outcomes are **derived, never stored**: a question counts as answered when
its id is in ``session.answers`` or ``session.raw_clips``, so a tab's label can
never drift from the model. A settled slot is view-only — its Next/Skip stay
disabled, so a finished answer can be neither re-advanced nor (from Story 52b)
re-recorded).

Epic 3 / Story 11 add a device pre-flight above the start row: the candidate
records a webcam clip and a mic clip, each is verified by
``mockmate.capture.preflight`` (frames + duration, signal above silence), and
the Start button stays disabled until both pass. The clips are never persisted
— recording and segmentation are Stories 12–13.

The one live :class:`~mockmate.models.Session` is held in memory in an
:class:`InterviewUIState`. Since Story 10 the shell (``mockmate.ui.tabs``)
creates that state and injects it into this panel *and* the Results panel,
so both tabs read the same session — single local user, so a single
in-process holder is the honest model (Epic 2 overview). The role picker is
disabled while a session is live, so a mid-interview role change cannot leave
the visible group disagreeing with ``session.role``.

Deliberately out of scope: a per-tab recorder (Story 52b), timer auto-advance
(the countdown just floors at 00:00), and flow ergonomics (Story 53). The
post-session summary itself lives in ``mockmate.ui.results_panel``.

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

from mockmate.capture.recorder import begin_recording, current_question_clip, end_recording
from mockmate.capture.segmenter import segment_current_answer
from mockmate.interview.questions import Question, QuestionBank
from mockmate.interview.session import advance_answer, begin_answer, start_session
from mockmate.models import Session, SessionStatus
from mockmate.pipeline import start_background_analysis
from mockmate.ui.permissions import (
    NOT_CHECKED,
    PROBE_JS,
    DevicePermission,
    PermissionState,
    parse_permission_result,
)

# Per-question countdown. Presentation-only (not a scoring threshold, so not
# rubric territory); easy to make configurable later if wanted.
QUESTION_SECONDS = 120

EMPTY_PROMPT = "_Pick a role above and press **Start interview** to begin._"
EMPTY_PROGRESS = "—"
EMPTY_COUNTDOWN = "**Time left:** —"
COMPLETE_PROMPT = "### Interview complete\n\n_Start a new interview to run another._"
COMPLETE_PROGRESS = "**Interview complete**"
#: Chrome status while the interview runs — the question itself lives in its tab.
CHROME_RUNNING = ""

# Per-slot status lines (Story 52a). Plain UI text — not rubric territory.
LOCKED_STATUS = "_Start the interview to answer._"
CURRENT_STATUS = "**Answering now.** Record your answer below, then Next or Skip."
ANSWERED_STATUS = "**Answered.** Settled — read it back, don't re-record it."
SKIPPED_STATUS = "**Skipped.** No answer was recorded for this question."
UPCOMING_STATUS = "_Upcoming — look ahead, or record this one when you get here._"

# Device pre-flight copy (Story 51). Plain UI text — not rubric territory.
DEVICE_INSTRUCTIONS = (
    "### Device check\n\n"
    "_Your browser is the authority on whether the camera and microphone work. "
    "Press **Check camera & mic** and allow both when it asks. Nothing is "
    "recorded here — Start unlocks as soon as both are granted._"
)
DEVICES_READY = "**Ready to start — the browser granted camera and microphone.**"
DEVICES_PENDING = "_Press **Check camera & mic** to grant both, then Start._"

# Answer-recording webcam (Story 12). Plain UI copy — device-sanity, not rubric.
RECORDING_LABEL = "Answer recording — press record while answering, stop when done"


@dataclass
class InterviewUIState:
    """The one live session plus the current question's countdown, and permissions."""

    session: Session | None = None
    index: int = 0
    seconds_left: int = QUESTION_SECONDS
    camera_permission: DevicePermission = NOT_CHECKED
    mic_permission: DevicePermission = NOT_CHECKED
    recordings_root: Path | None = None


@dataclass(frozen=True)
class InterviewChrome:
    """The session-level surface above the question tabs — plain values.

    ``status`` carries only the two states that are not a question: the empty
    prompt before a session exists and the completion notice after one. During
    the interview the question itself lives in its own tab, so ``status`` is
    blank and the live question is the tab the candidate is looking at.

    ``can_advance``/``can_skip`` are the live slot's own gates, read straight
    from :func:`render_tab` so the chrome's buttons can never disagree with the
    tab the candidate is reading. Story 52a4 moves the buttons into that tab and
    drops both fields.
    """

    status: str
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


#: What any slot renders when its group is not the live one, and what a
#: recorded question reads as once its answer is settled behind the boundary.
LOCKED_TAB = QuestionTabView(LOCKED_STATUS, False, False, False)
UPCOMING_TAB = QuestionTabView(UPCOMING_STATUS, False, False, False)
ANSWERED_TAB = QuestionTabView(ANSWERED_STATUS, False, False, False)
SKIPPED_TAB = QuestionTabView(SKIPPED_STATUS, False, False, False)


@dataclass(frozen=True)
class QuestionTab:
    """The components of one question tab, plus the question they render.

    Story 52a3: read-only - the prompt and the slot's status. Story 52a4 adds
    this tab's own Next and Skip.
    """

    index: int
    question: Question
    prompt: gr.Markdown
    status: gr.Markdown


@dataclass(frozen=True)
class RoleGroup:
    """One role's tab group: the container plus its question tabs, in order.

    ``tabs`` is the :class:`gr.Tabs` the group's slots live in — the handle the
    start handler uses to reveal the group and the live handler uses to move the
    selection. ``outputs`` is the ordered list every repaint of the group writes,
    so one closure serves all of its tabs.
    """

    role: str
    tabs: gr.Tabs
    questions: tuple[Question, ...]
    slots: tuple[QuestionTab, ...]
    outputs: tuple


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


def render_chrome(state: InterviewUIState) -> InterviewChrome:
    """Pure view of the session-level chrome — the single source of display truth.

    The question itself is not here: Story 52a moved it into its own tab, so
    ``status`` carries only the empty prompt and the completion notice, and the
    countdown/progress track whichever answer is live.
    """
    if state.session is None:
        return InterviewChrome(
            status=EMPTY_PROMPT,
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
            status=COMPLETE_PROMPT,
            progress=COMPLETE_PROGRESS,
            countdown=EMPTY_COUNTDOWN,
            can_advance=False,
            can_skip=False,
            timer_running=False,
            can_change_role=True,
        )
    live = render_tab(state, state.index, session.question_ids[state.index])
    return InterviewChrome(
        status=CHROME_RUNNING,
        progress=f"**Question {state.index + 1} of {len(session.question_ids)}**",
        countdown=f"**Time left:** {format_time(state.seconds_left)}",
        can_advance=live.can_advance,
        can_skip=live.can_skip,
        timer_running=state.seconds_left > 0,
        can_change_role=False,
    )


def _answered_ids(session: Session) -> set[str]:
    """Question ids holding media: segmented answers plus clips not yet moved.

    Derived, never stored, so a tab's label cannot drift from the model — a
    recorded take shows as answered whether Story 13 has segmented it yet or not.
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
        return LOCKED_TAB
    answered = question_id in _answered_ids(session)
    if session.status is not SessionStatus.IN_PROGRESS:
        # Completed: no answer is live, so every question has been settled one
        # way or the other.
        return ANSWERED_TAB if answered else SKIPPED_TAB
    if index == state.index:
        return QuestionTabView(
            CURRENT_STATUS,
            True,
            current_question_clip(session) is not None,
            True,
        )
    if answered:
        return ANSWERED_TAB
    if index < state.index:
        return SKIPPED_TAB
    return UPCOMING_TAB


def _status_line(label: str, permission: DevicePermission) -> str:
    """Render one device permission as ``**Label:** <evidence>``."""
    return f"**{label}:** {permission.message}"


def render_preflight(state: InterviewUIState) -> PreflightView:
    """Pure view of the device permissions — the Start gate's single source of truth."""
    granted = PermissionState.GRANTED
    ready = state.camera_permission.state is granted and state.mic_permission.state is granted
    return PreflightView(
        camera_status=_status_line("Camera", state.camera_permission),
        mic_status=_status_line("Mic", state.mic_permission),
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

    Calls Story 9's ``advance_answer`` — an in-progress session either moves
    its logical boundary to the next question or transitions to ``COMPLETED``
    when it was the last one. Next and Skip are identical here; the recording
    behaviour in Epic 3 tells them apart on the recording front.

    Epic 10 / Story 52a: ``tab_index`` is the slot whose Next/Skip was pressed.
    Only the live slot may move the machine — a click on a settled or upcoming
    tab is navigation, not an answer boundary — so a wrong tab is a no-op rather
    than a second segmentation of an already-advanced question.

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
        view.status,
        view.progress,
        view.countdown,
        gr.update(interactive=view.can_advance),
        gr.update(interactive=view.can_skip),
        gr.Timer(active=view.timer_running),
        gr.update(interactive=view.can_change_role),
    )


def to_tab_outputs(view: QuestionTabView) -> tuple:
    """Translate one tab view into its slot's Gradio outputs (order = slot order)."""
    return (view.status,)


def to_panel_outputs(
    state: InterviewUIState,
    groups: dict[str, RoleGroup],
    *,
    selected: int,
) -> tuple:
    """Every panel output for the current state: chrome, then each group, then its slots.

    One flat list keeps the wiring honest — start, advance and the recorder all
    repaint the same set, and a group that is not the live one is revealed
    hidden with every slot locked, so only the running role's tabs are usable.
    ``selected`` moves the tab bar: the handlers pass the live answer's index, so
    a repaint is also the "go to the question I am answering" gesture.
    """
    session = state.session
    live_role = session.role if session is not None else None
    updates: list = [*to_chrome_outputs(render_chrome(state))]
    for group in groups.values():
        is_live = group.role == live_role
        updates.append(gr.Tabs(visible=is_live, selected=selected if is_live else 0))
        for slot in group.slots:
            view = render_tab(state, slot.index, slot.question.id) if is_live else LOCKED_TAB
            updates.extend(to_tab_outputs(view))
    return tuple(updates)


def _build_slot(state: InterviewUIState, question: Question, index: int) -> QuestionTab:
    """One question tab: its prompt and its status line.

    Read-only in Story 52a3 — Next and Skip stay in the chrome, gated off this
    slot's own view, so the question and its buttons can never disagree. Story
    52a4 moves the buttons in here.
    """
    with gr.Column():
        prompt = gr.Markdown(
            f"### {question.prompt}\n\n_({question.topic}, difficulty {question.difficulty}/5)_"
        )
        status = gr.Markdown(LOCKED_STATUS)
    return QuestionTab(index, question, prompt, status)


def _build_group(state: InterviewUIState, bank: QuestionBank, role: str) -> RoleGroup:
    """Build one role's tab group — a tab per question, in bank order.

    The group starts hidden and is revealed by the first repaint that makes it
    live. One group per role (rather than one rebuilt per Start) is what Gradio's
    build-once model allows, and a group holds exactly its own role's questions
    so a slot is never a phantom.
    """
    questions = tuple(bank.questions_for_role(role))
    with gr.Tabs(visible=False) as tabs:
        slots = []
        for index, question in enumerate(questions):
            with gr.Tab(f"Q{index + 1} · {question.topic}"):
                slots.append(_build_slot(state, question, index))
    return RoleGroup(
        role=role,
        tabs=tabs,
        questions=questions,
        slots=tuple(slots),
        outputs=(
            tabs,
            *(component for slot in slots for component in _slot_components(slot)),
        ),
    )


def _slot_components(slot: QuestionTab) -> tuple:
    """One slot's components in the order :func:`to_tab_outputs` writes them."""
    return (slot.status,)


@dataclass(frozen=True)
class InterviewPanel:
    """The assembled Interview panel's components — the handle a test asserts on.

    Story 52a3a: :func:`interview_panel` used to return nothing, so the only way
    to reach the panel was to test the pure view functions sitting beside it. That
    is how Story 52a3 shipped the question rendered *below* the recorder on a
    fully green suite: nothing ever built the panel and looked at it. The panel
    now hands back what it built, so the render path itself is testable.

    Mirrors :class:`~mockmate.ui.results_panel.ResultsPanel`, which the shell
    already consumes the same way.
    """

    check_button: gr.Button
    probe_result: gr.Textbox
    role_picker: gr.Dropdown
    start_button: gr.Button
    groups: dict[str, RoleGroup]
    answer_recorder: gr.Video
    skip_button: gr.Button
    next_button: gr.Button
    preflight_outputs: tuple
    panel_outputs: tuple


def interview_panel(state: InterviewUIState) -> InterviewPanel:
    """Fill the Interview tab: device check, role picker, chrome, tabs, recorder.

    Reads top to bottom in the order the candidate reads it: the device check,
    then the role picker, then the session chrome and **the question tabs**, then
    the recorder box they act on, then Next/Skip.

    ``state`` is the shell's shared :class:`InterviewUIState` (Story 10) — the
    same instance the Results tab reads. Must be called inside a ``gr.Blocks``
    context (the shell's ``gr.Tab``). Returns the :class:`InterviewPanel` it
    built; the shell ignores it, tests assert on it.
    """
    bank = QuestionBank.load_from_dir()
    initial = render_chrome(state)
    preflight = render_preflight(state)
    roles = bank.roles()

    with gr.Column():
        gr.Markdown(DEVICE_INSTRUCTIONS)
        check_button = gr.Button("Check camera & mic", variant="primary")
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

    status = gr.Markdown(initial.status)
    progress = gr.Markdown(initial.progress)
    countdown = gr.Markdown(initial.countdown)
    countdown_timer = gr.Timer(value=1, active=initial.timer_running)

    # Story 52a3a: the question tabs sit where the chrome's prompt used to sit —
    # above the recorder and the buttons. Story 52a3 built them last, which put
    # the question the candidate is meant to read *below* the box they record
    # into. The question is what they read; the recorder is what they act on.
    groups: dict[str, RoleGroup] = {}
    for role in roles:
        groups[role] = _build_group(state, bank, role)

    answer_recorder = gr.Video(
        sources=["webcam"],
        include_audio=True,
        webcam_options=gr.WebcamOptions(mirror=False),
        label=RECORDING_LABEL,
    )

    # Story 52a3: Next/Skip still sit in the chrome and are driven by the live
    # slot's gates, so the question and its buttons are never out of step. 52a4
    # moves both into the tab.
    with gr.Row():
        skip_button = gr.Button("Skip", interactive=initial.can_skip)
        next_button = gr.Button("Next", variant="primary", interactive=initial.can_advance)

    chrome_outputs = [
        status, progress, countdown, next_button, skip_button,
        countdown_timer, role_picker,
    ]
    preflight_outputs = [camera_status, mic_status, readiness, start_button]
    # One flat list, in the order `to_panel_outputs` writes it: chrome, then each
    # group's own slice. A group's `outputs` is that slice, so the wiring can
    # never drift from the repaint it is bound to.
    panel_outputs = [
        *chrome_outputs,
        *(component for group in groups.values() for component in group.outputs),
    ]

    def on_permission_result(payload: object) -> tuple:
        """Record what the browser granted (Story 51) and re-gate Start.

        The one ``probe_result`` input is load-bearing — see :data:`PROBE_JS`.
        """
        state.camera_permission, state.mic_permission = parse_permission_result(payload)
        return to_preflight_outputs(render_preflight(state))

    def on_start(role: str | None) -> tuple:
        if role is not None:
            start_interview(state, role, bank)
        return to_panel_outputs(state, groups, selected=0)

    def on_advance() -> tuple:
        # Story 21: completing the session kicks voice analysis onto a
        # background thread — the Results tab polls until it finishes.
        advance_question(state, state.index, on_complete=start_background_analysis)
        return to_panel_outputs(state, groups, selected=state.index)

    def on_tick() -> tuple:
        """Repaint the chrome only — never the tab bar, so a candidate reading
        ahead is not yanked back to the live question once a second."""
        tick(state)
        return to_chrome_outputs(render_chrome(state))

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

        ``end_recording`` upserts on retake; a fresh clip settles the tab (and so
        re-enables Next on the *next* question) via the gated ``render_tab``
        below. No advance happens here — Next/Skip own it.
        """
        if path and state.session is not None and state.session.recording_question_id is not None:
            end_recording(state.session, path)
        return to_panel_outputs(state, groups, selected=state.index)

    # Load-bearing: a js= return maps positionally onto the declared inputs.
    probe_result = gr.Textbox(visible=False, elem_id="permission-probe-result")
    check_button.click(
        on_permission_result, inputs=probe_result, outputs=preflight_outputs, js=PROBE_JS
    )
    start_button.click(on_start, inputs=role_picker, outputs=panel_outputs)
    next_button.click(on_advance, inputs=None, outputs=panel_outputs)
    skip_button.click(on_advance, inputs=None, outputs=panel_outputs)
    countdown_timer.tick(on_tick, inputs=None, outputs=chrome_outputs)
    answer_recorder.start_recording(on_recording_started, inputs=None, outputs=None)
    answer_recorder.stop_recording(
        on_recording_stopped, inputs=answer_recorder, outputs=panel_outputs
    )

    return InterviewPanel(
        check_button=check_button,
        probe_result=probe_result,
        role_picker=role_picker,
        start_button=start_button,
        groups=groups,
        answer_recorder=answer_recorder,
        skip_button=skip_button,
        next_button=next_button,
        preflight_outputs=tuple(preflight_outputs),
        panel_outputs=tuple(panel_outputs),
    )

