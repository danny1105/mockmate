"""Epic 2 / Story 8 + Story 9 + Epic 10 / Story 52a: question-presentation UI flow tests.

Handlers take an explicit ``InterviewUIState``, so the whole
start → advance → tick → complete sequence is unit-tested without launching
Gradio; one build test covers the panel's event wiring inside a Blocks context.

Story 52a covers the per-question tab *views* (52a1) and the Gradio tab groups
that render them (52a3): which slot is live, which are settled, which are still
upcoming — and the rule that only the live slot may move the state machine.
"""

import asyncio
import json
from pathlib import Path

import gradio as gr
import pytest

from mockmate.capture.recorder import begin_recording, end_recording
from mockmate.interview.questions import QuestionBank
from mockmate.models import SessionStatus
from mockmate.ui.interview_panel import (
    ANSWERED_STATUS,
    COMPLETE_PROGRESS,
    COMPLETE_PROMPT,
    CURRENT_STATUS,
    DEVICES_PENDING,
    DEVICES_READY,
    EMPTY_COUNTDOWN,
    EMPTY_PROGRESS,
    EMPTY_PROMPT,
    LOCKED_STATUS,
    QUESTION_SECONDS,
    SKIPPED_STATUS,
    UPCOMING_STATUS,
    InterviewUIState,
    QuestionTabView,
    _build_group,
    _slot_components,
    advance_question,
    format_time,
    interview_panel,
    render_chrome,
    render_preflight,
    render_tab,
    start_interview,
    tick,
    to_chrome_outputs,
    to_panel_outputs,
)
from mockmate.ui.permissions import PROBE_JS, PermissionState, parse_permission_result
from mockmate.ui.results_panel import EMPTY_RESULTS, results_markdown
from mockmate.ui.tabs import interview_tab


@pytest.fixture(autouse=True)
def _no_real_ffmpeg(monkeypatch):
    """Segmentation must never run a real ffmpeg in UI tests: force the
    keep-the-raw-clip fallback so every boundary advance is hermetic."""
    from mockmate.capture import convert

    monkeypatch.setattr(convert, "ffmpeg_available", lambda name=None: None)


def question(i: int, role: str) -> dict:
    return {
        "id": f"q_{i:03d}",
        "role": role,
        "topic": "system_design",
        "difficulty": 3,
        "prompt": f"Prompt {i}",
        "reference_points": [],
        "depth_notes": "d",
    }


def make_bank(role: str, tmp_path: Path, n: int = 3) -> QuestionBank:
    (tmp_path / "bank.json").write_text(json.dumps([question(i, role) for i in range(1, n + 1)]))
    return QuestionBank.load_from_dir(tmp_path)


def tab(state: InterviewUIState, index: int) -> QuestionTabView:
    """The view of the tab holding question ``index`` (fixture ids are ``q_001``…)."""
    return render_tab(state, index, f"q_{index + 1:03d}")


def make_two_role_bank(tmp_path: Path) -> QuestionBank:
    """Two roles, so one tab group per role can be told apart in a repaint."""
    (tmp_path / "a.json").write_text(json.dumps([question(i, "senior_backend") for i in (1, 2)]))
    (tmp_path / "b.json").write_text(json.dumps([question(i, "ml") for i in (3, 4)]))
    return QuestionBank.load_from_dir(tmp_path)


def record_current_answer(state: InterviewUIState, name: str = "answer.webm") -> None:
    """Simulate the webcam recorder: write a real raw clip, then begin+stop one take."""
    raw_root = Path(state.recordings_root)
    raw_root.mkdir(parents=True, exist_ok=True)
    src = raw_root / f"raw-{name}"
    src.write_bytes(b"fake webm bytes")
    begin_recording(state.session)
    end_recording(state.session, str(src))


@pytest.fixture
def bank(tmp_path: Path) -> QuestionBank:
    return make_bank("senior_backend", tmp_path)


@pytest.fixture
def two_role_bank(tmp_path: Path) -> QuestionBank:
    return make_two_role_bank(tmp_path)


@pytest.fixture
def state(tmp_path: Path) -> InterviewUIState:
    return InterviewUIState(recordings_root=tmp_path)


class TestFormatTime:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(0, "00:00"), (59, "00:59"), (60, "01:00"), (75, "01:15"), (120, "02:00"), (-3, "00:00")],
    )
    def test_mm_ss(self, seconds, expected):
        assert format_time(seconds) == expected


class TestChrome:
    """Story 52a2/52a3: the session-level surface, and the role lock."""

    def test_pre_start_empty_state(self, state, bank):
        view = render_chrome(state)
        assert view.status == EMPTY_PROMPT
        assert view.progress == EMPTY_PROGRESS
        assert view.countdown == EMPTY_COUNTDOWN
        assert view.can_advance is False
        assert view.timer_running is False
        assert view.can_change_role is True  # nothing to lock yet

    def test_status_is_blank_while_a_question_is_live(self, state, bank):
        """Story 52a3: the question lives in its own tab, not in the chrome."""
        start_interview(state, "senior_backend", bank)
        view = render_chrome(state)
        assert view.status == ""  # no double-printed question
        assert view.progress == "**Question 1 of 3**"
        assert view.countdown == "**Time left:** 02:00"
        assert view.can_advance is False  # story 12: Next waits for a recorded clip
        assert view.can_skip is True
        assert view.timer_running is True
        assert view.can_change_role is False  # story 52a2: the role is fixed mid-run

    def test_role_unlocks_again_after_completion(self, state, bank):
        """Story 52a2: the lock is about live answers, not about the session."""
        start_interview(state, "senior_backend", bank)
        for _ in range(3):
            advance_question(state, state.index)
        assert render_chrome(state).can_change_role is True

    def test_next_gated_on_captured_clip(self, state, bank):
        start_interview(state, "senior_backend", bank)
        assert render_chrome(state).can_advance is False
        record_current_answer(state)
        view = render_chrome(state)
        assert view.can_advance is True
        assert view.can_skip is True
        assert state.session.raw_clips[0].question_id == "q_001"


class TestStartInterview:
    def test_creates_live_session_seeded_from_bank(self, state, bank):
        start_interview(state, "senior_backend", bank)
        assert state.session is not None
        assert state.session.role == "senior_backend"
        assert state.session.question_ids == ["q_001", "q_002", "q_003"]
        assert state.session.status is SessionStatus.IN_PROGRESS  # story 9: first answer opens
        assert state.session.started_at is not None
        assert state.session.current_question_id == "q_001"

    def test_resets_index_and_countdown(self, state, bank):
        start_interview(state, "senior_backend", bank)
        advance_question(state, state.index)
        tick(state)
        start_interview(state, "senior_backend", bank)
        assert state.index == 0
        assert state.seconds_left == QUESTION_SECONDS

    def test_unknown_role_raises(self, state, bank):
        with pytest.raises(ValueError, match="no questions for role"):
            start_interview(state, "ml", bank)


class TestAdvanceQuestion:
    def test_moves_to_next_and_resets_countdown(self, state, bank):
        start_interview(state, "senior_backend", bank)
        tick(state)
        tick(state)
        advance_question(state, state.index)
        assert state.index == 1
        assert state.seconds_left == QUESTION_SECONDS
        assert state.session.current_question_id == "q_002"

    def test_advancing_past_last_completes(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for _ in range(5):
            advance_question(state, state.index)
        assert state.session.status is SessionStatus.COMPLETED
        assert state.session.completed_at is not None
        assert state.session.current_question_id is None
        assert state.index == 2
        advance_question(state, state.index)  # completed is a UI no-op, not an error
        assert state.session.status is SessionStatus.COMPLETED

    def test_noop_without_session(self, state):
        advance_question(state, state.index)
        assert state.session is None
        assert state.index == 0

    def test_on_complete_fires_only_at_completion(self, state, bank):
        fired: list[SessionStatus] = []
        start_interview(state, "senior_backend", bank)
        for _ in range(2):
            advance_question(state, state.index, on_complete=lambda s: fired.append(s.status))
        assert fired == []
        advance_question(state, state.index, on_complete=lambda s: fired.append(s.status))
        assert fired == [SessionStatus.COMPLETED]

    def test_on_complete_not_called_when_session_not_completed(self, state, bank):
        fired = []
        start_interview(state, "senior_backend", bank)
        advance_question(state, state.index, on_complete=lambda s: fired.append(s))
        assert fired == []
        assert state.session.status is SessionStatus.IN_PROGRESS

    def test_view_stays_interactive_until_completed(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for _ in range(2):
            record_current_answer(state)
            advance_question(state, state.index)
        view = render_chrome(state)
        assert view.can_skip is True  # the last answer must still be finishable
        assert view.can_advance is False  # ...but only once it has a clip
        assert view.progress == "**Question 3 of 3**"
        record_current_answer(state)
        assert render_chrome(state).can_advance is True

    def test_skip_advances_without_a_clip(self, state, bank):
        start_interview(state, "senior_backend", bank)
        advance_question(state, state.index)
        assert state.index == 1
        assert state.session.current_question_id == "q_002"

    def test_recorded_answers_follow_the_boundary(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for _ in range(3):
            record_current_answer(state)
            advance_question(state, state.index)
        assert {meta.question_id for meta in state.session.answers} == {"q_001", "q_002", "q_003"}
        assert state.session.raw_clips == []  # story 13: segmented clips move into answers
        assert state.session.status is SessionStatus.COMPLETED


class TestTab:
    """Story 52a1: one tab per question, with exactly one live slot."""

    def test_every_tab_locked_before_start(self, state):
        for index in range(3):
            assert tab(state, index) == QuestionTabView(LOCKED_STATUS, False, False, False)

    def test_first_tab_live_and_next_gated_on_a_clip(self, state, bank):
        start_interview(state, "senior_backend", bank)
        view = tab(state, 0)
        assert view.status == CURRENT_STATUS
        assert view.is_current is True
        assert view.can_advance is False  # story 12: Next waits for a recorded clip
        assert view.can_skip is True

    def test_later_tabs_are_upcoming_and_inert(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for index in (1, 2):
            view = tab(state, index)
            assert view.status == UPCOMING_STATUS
            assert (view.is_current, view.can_advance, view.can_skip) == (False, False, False)

    def test_a_take_keeps_its_tab_live_until_advanced_past(self, state, bank):
        """A recorded take is still the open answer — re-takeable, and Next opens."""
        start_interview(state, "senior_backend", bank)
        record_current_answer(state)
        view = tab(state, 0)
        assert view.status == CURRENT_STATUS
        assert view.is_current is True
        assert view.can_advance is True  # the clip un-gates Next (story 12)
        advance_question(state, state.index)
        assert tab(state, 0).status == ANSWERED_STATUS  # ...and now it is settled

    def test_outcome_is_derived_from_segmented_answers_too(self, state, bank):
        """Story 52a1: a tab reads ``session.answers`` as well as raw clips."""
        start_interview(state, "senior_backend", bank)
        record_current_answer(state)
        advance_question(state, state.index)
        assert state.session.raw_clips == []  # story 13 moved the clip into answers
        assert tab(state, 0).status == ANSWERED_STATUS

    def test_advancing_promotes_the_next_tab(self, state, bank):
        start_interview(state, "senior_backend", bank)
        advance_question(state, state.index)  # skipped, nothing recorded
        assert tab(state, 0).status == SKIPPED_STATUS
        assert tab(state, 1).status == CURRENT_STATUS
        assert tab(state, 1).is_current is True

    def test_settled_tab_can_never_be_re_advanced(self, state, bank):
        """Story 52a1: a past tab is view-only — its own Next is a no-op."""
        start_interview(state, "senior_backend", bank)
        record_current_answer(state)
        advance_question(state, state.index)
        assert state.index == 1
        advance_question(state, 0)  # the settled tab's Next
        assert state.index == 1
        assert state.session.current_question_id == "q_002"

    def test_every_tab_locks_on_completion(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for _ in range(3):
            advance_question(state, state.index)
        for index in range(3):
            view = tab(state, index)
            assert view.status == SKIPPED_STATUS
            assert (view.is_current, view.can_advance, view.can_skip) == (False, False, False)


class TestCompletion:
    def test_advance_from_last_question_renders_completion(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for _ in range(3):
            advance_question(state, state.index)
        view = render_chrome(state)
        assert state.session.status is SessionStatus.COMPLETED
        assert view.status == COMPLETE_PROMPT
        assert view.progress == COMPLETE_PROGRESS
        assert view.countdown == EMPTY_COUNTDOWN
        assert view.can_advance is False
        assert view.timer_running is False
        assert view.can_change_role is True  # nothing to lock yet

    def test_start_interview_after_completion_is_fresh(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for _ in range(3):
            advance_question(state, state.index)
        old_id = state.session.session_id
        start_interview(state, "senior_backend", bank)
        assert state.session.status is SessionStatus.IN_PROGRESS
        assert state.session.session_id != old_id
        assert state.session.started_at is not None


class TestTick:
    def test_decrements_once(self, state, bank):
        start_interview(state, "senior_backend", bank)
        tick(state)
        assert state.seconds_left == QUESTION_SECONDS - 1

    def test_floors_at_zero_without_auto_advance(self, state, bank):
        start_interview(state, "senior_backend", bank)
        for _ in range(QUESTION_SECONDS + 10):
            tick(state)
        assert state.seconds_left == 0
        assert state.index == 0
        assert render_chrome(state).timer_running is False

    def test_noop_without_session(self, state):
        tick(state)
        assert state.seconds_left == QUESTION_SECONDS


class TestResultsAfterFlow:
    """Story 10: the Results body follows the live session through the flow."""

    def test_empty_until_completed_then_summary(self, state, bank):
        assert results_markdown(state.session) == EMPTY_RESULTS
        start_interview(state, "senior_backend", bank)
        assert results_markdown(state.session) == EMPTY_RESULTS  # in progress
        for _ in range(3):
            record_current_answer(state)
            advance_question(state, state.index)
        md = results_markdown(state.session)
        assert "**Role:** senior_backend" in md
        assert "**Questions answered:** 3" in md
        assert "**Total duration:**" in md

    def test_skipped_answers_are_not_counted(self, state, bank):
        """Story 14a: the summary counts recorded segments, not questions traversed."""
        start_interview(state, "senior_backend", bank)
        for _ in range(3):
            advance_question(state, state.index)  # Skip — nothing recorded or segmented
        md = results_markdown(state.session)
        assert "**Role:** senior_backend" in md
        assert "**Questions answered:** 0" in md
        assert "**Recorded answers:**" not in md


class TestPanelBuild:
    def test_interview_tab_builds_with_controls(self):
        with gr.Blocks():
            tab = interview_tab(InterviewUIState())
        assert isinstance(tab, gr.Tab)

    def test_group_is_one_hidden_tab_per_question(self, state, two_role_bank):
        """Story 52a3: a group is built once, hidden, holding exactly its questions."""
        with gr.Blocks():
            group = _build_group(state, two_role_bank, "senior_backend")
        assert [slot.question.id for slot in group.slots] == ["q_001", "q_002"]
        assert group.tabs.visible is False
        # `outputs` is the ordered list a repaint writes, so wiring can never
        # drift from the repaint it is bound to.
        assert group.outputs == (group.tabs, *(c for s in group.slots for c in _slot_components(s)))


class TestPanelOutputs:
    """Story 52a3: the repaint reveals the live role and locks every other one."""

    def build_groups(self, state, bank):
        with gr.Blocks():
            return {role: _build_group(state, bank, role) for role in bank.roles()}

    def repaint(self, state, groups, *, selected=0):
        """The panel outputs, plus where each role's block starts in that list."""
        out = to_panel_outputs(state, groups, selected=selected)
        start = len(to_chrome_outputs(render_chrome(state)))
        at = {}
        for role in groups:  # same insertion order to_panel_outputs walks
            at[role] = start
            start += len(groups[role].outputs)
        return out, at

    def test_before_start_every_group_is_hidden_and_locked(self, state, two_role_bank):
        groups = self.build_groups(state, two_role_bank)
        out, at = self.repaint(state, groups)
        for role, index in at.items():
            assert out[index].visible is False, role
            assert out[index + 1] == LOCKED_STATUS

    def test_only_the_running_role_is_revealed(self, state, two_role_bank):
        groups = self.build_groups(state, two_role_bank)
        start_interview(state, "senior_backend", two_role_bank)
        out, at = self.repaint(state, groups)
        live = at["senior_backend"]
        assert out[live].visible is True
        assert out[live + 1] == CURRENT_STATUS
        assert out[live + 2] == UPCOMING_STATUS
        other = at["ml"]
        assert out[other].visible is False
        assert out[other + 1] == LOCKED_STATUS

    def test_selection_follows_the_live_answer(self, state, two_role_bank):
        groups = self.build_groups(state, two_role_bank)
        start_interview(state, "senior_backend", two_role_bank)
        advance_question(state, state.index)
        out, at = self.repaint(state, groups, selected=state.index)
        live = at["senior_backend"]
        assert out[live].selected == 1
        assert out[live + 1] == SKIPPED_STATUS  # behind the answer boundary
        assert out[live + 2] == CURRENT_STATUS  # ...and the second tab is now live

    def test_a_recorded_answer_reads_as_answered(self, state, two_role_bank):
        groups = self.build_groups(state, two_role_bank)
        start_interview(state, "senior_backend", two_role_bank)
        record_current_answer(state)
        advance_question(state, state.index)
        out, at = self.repaint(state, groups, selected=state.index)
        assert out[at["senior_backend"] + 1] == ANSWERED_STATUS


class TestPermissionProbe:
    """Story 51: mapping the probe's JSON payload onto the Start gate."""

    @staticmethod
    def _payload(camera: str, mic: str) -> str:
        return json.dumps({"v": 1, "camera": camera, "mic": mic})

    def test_granted_both_unlocks_start(self):
        state = InterviewUIState()
        assert render_preflight(state).can_start is False, "not checked yet"
        state.camera_permission, state.mic_permission = parse_permission_result(
            self._payload("granted", "granted")
        )
        view = render_preflight(state)
        assert view.can_start is True
        assert view.readiness == DEVICES_READY

    def test_denied_camera_leaves_start_locked(self):
        state = InterviewUIState()
        state.camera_permission, state.mic_permission = parse_permission_result(
            self._payload("denied", "granted")
        )
        view = render_preflight(state)
        assert view.can_start is False
        assert view.readiness == DEVICES_PENDING
        assert "denied" in view.camera_status

    def test_one_unreadable_token_does_not_hide_the_other_device(self):
        """Devices resolve independently — a garbled mic must not mask the camera."""
        state = InterviewUIState()
        state.camera_permission, state.mic_permission = parse_permission_result(
            self._payload("granted", "???")
        )
        view = render_preflight(state)
        assert state.camera_permission.state is PermissionState.GRANTED
        assert "couldn't read" in view.mic_status
        assert view.can_start is False, "one good device is not enough"

    def test_missing_key_is_unreadable(self):
        camera, mic = parse_permission_result('{"v": 1, "camera": "granted"}')
        assert camera.state is PermissionState.GRANTED
        assert mic.state is PermissionState.UNKNOWN
        assert "couldn't read" in mic.message

    def test_malformed_json_is_unreadable(self):
        camera, mic = parse_permission_result("not json at all")
        assert camera.state is PermissionState.UNKNOWN
        assert mic.state is PermissionState.UNKNOWN
        assert "couldn't read" in camera.message

    def test_empty_payload_is_unreadable(self):
        for empty in ("", None, [], {}):
            camera, mic = parse_permission_result(empty)
            assert camera.state is PermissionState.UNKNOWN, empty
            assert mic.state is PermissionState.UNKNOWN, empty

    def test_unavailable_is_distinct_from_denied(self):
        """No device and 'you said no' need different advice."""
        _, mic = parse_permission_result(self._payload("granted", "unavailable"))
        assert mic.state is PermissionState.UNAVAILABLE
        assert "no device" in mic.message

    def test_probe_js_stops_its_tracks(self):
        """The probe must not leave the camera light on."""
        assert "getUserMedia" in PROBE_JS
        assert "getTracks" in PROBE_JS and "stop()" in PROBE_JS

    def test_probe_js_returns_one_json_string(self):
        """The contract: a bare JSON string, not a positional array (see PROBE_JS)."""
        assert "JSON.stringify" in PROBE_JS
        assert "return [" not in PROBE_JS, "must not return a positional array"


class TestAssembledDeviceCheck:
    """Story 51: the device check the candidate actually sees.

    The browser half cannot be tested from Python — the human clicks the button
    and watches the prompt. These pin the part Python *does* own, going through
    **Gradio's real marshalling** (``process_api``, with the payload the
    frontend actually sends) rather than calling the handler directly.

    That distinction is the whole point: Story 51a first shipped with the handler
    wired ``inputs=None``, so Gradio discarded the probe's result. Every test
    still passed, because each called the handler directly with a value the real
    bridge would never have delivered. Green tests, broken app.
    """

    @pytest.fixture
    def built(self, monkeypatch, tmp_path):
        bank = make_two_role_bank(tmp_path)
        monkeypatch.setattr(QuestionBank, "load_from_dir", staticmethod(lambda root=None: bank))
        state = InterviewUIState(recordings_root=tmp_path)
        with gr.Blocks() as demo:
            panel = interview_panel(state)
        probe = next(
            bf for bf in demo.fns.values() if getattr(bf, "name", None) == "on_permission_result"
        )
        return state, demo, panel, probe

    @staticmethod
    def _send(demo, probe, payload):
        return asyncio.run(demo.process_api(probe, [payload]))["data"]

    def test_record_to_verify_widgets_are_gone(self, built):
        """No more 'record a short clip in each box' — that step is retired."""
        _state, demo, _panel, _probe = built
        components = demo.get_config_file()["components"]
        labels = [c.get("props", {}).get("label") or "" for c in components]
        assert not any("Camera check" in label for label in labels)
        assert not any("Mic check" in label for label in labels)

    def test_probe_declares_an_input(self, built):
        """The 51a regression: ``inputs=None`` made Gradio drop the payload."""
        _state, _demo, panel, probe = built
        assert len(probe.inputs) >= 1, (
            "js= results map positionally onto declared inputs; with none, "
            "the probe's answer is silently discarded"
        )
        assert list(probe.inputs) == [panel.probe_result]
        assert panel.probe_result.visible is False, "carries the answer, not user input"

    def test_probe_button_is_wired_to_the_preflight_outputs(self, built):
        _state, _demo, panel, probe = built
        assert tuple(probe.outputs) == panel.preflight_outputs
        assert probe.js, "the probe never runs without js="

    def test_granted_permission_unlocks_start_through_real_marshalling(self, built):
        """End-to-end minus the browser: JSON string -> Gradio -> handler -> gate."""
        state, demo, panel, probe = built
        assert state.session is None
        updates = self._send(
            demo, probe, json.dumps({"v": 1, "camera": "granted", "mic": "granted"})
        )
        assert state.camera_permission.state is PermissionState.GRANTED
        assert state.mic_permission.state is PermissionState.GRANTED
        # last preflight output is the Start button's interactivity
        assert updates[-1]["interactive"] is True

    def test_denied_permission_leaves_start_disabled(self, built):
        _state, demo, _panel, probe = built
        updates = self._send(
            demo, probe, json.dumps({"v": 1, "camera": "denied", "mic": "granted"})
        )
        assert updates[-1]["interactive"] is False

    def test_malformed_js_return_shows_the_honest_failure_state(self, built):
        """Garbage from the browser must never unlock Start, and must say so."""
        state, demo, _panel, probe = built
        updates = self._send(demo, probe, "<<not json>>")
        assert state.camera_permission.state is PermissionState.UNKNOWN
        assert updates[-1]["interactive"] is False
        assert "couldn't read" in updates[0]


class TestAssembledPanel:
    """Story 52a3a: assert on the panel that is actually built and shown.

    Every other class here tests a pure function in isolation. That is exactly
    how Story 52a3 shipped the question rendered *below* the recorder on a fully
    green suite — nothing in the test suite ever built the panel and looked at
    it. These tests call :func:`interview_panel` and inspect what it assembled.
    """

    @pytest.fixture
    def built(self, monkeypatch, tmp_path):
        """The real panel, built over a two-role bank so roles are tellable apart."""
        bank = make_two_role_bank(tmp_path)
        monkeypatch.setattr(QuestionBank, "load_from_dir", staticmethod(lambda root=None: bank))
        state = InterviewUIState(recordings_root=tmp_path)
        with gr.Blocks() as demo:
            panel = interview_panel(state)
        return state, demo, panel

    def test_one_group_per_role_each_with_a_tab_per_question(self, built):
        _state, _demo, panel = built
        assert set(panel.groups) == {"senior_backend", "ml"}

    def test_tabs_are_ordered_by_the_bank(self, built):
        """Tab order must be the bank's order, not alphabetical or arbitrary."""
        _state, _demo, panel = built
        group = panel.groups["senior_backend"]
        assert [slot.question.id for slot in group.slots] == ["q_001", "q_002"]
        assert [slot.index for slot in group.slots] == [0, 1]

    def test_each_tab_shows_its_own_question_prompt(self, built):
        """The question text must be on the screen, not just in the state."""
        _state, _demo, panel = built
        prompts = [slot.prompt.value for slot in panel.groups["senior_backend"].slots]
        assert "Prompt 1" in prompts[0]
        assert "Prompt 2" in prompts[1]
        assert prompts[0] != prompts[1], "each tab must carry its own question"

    def test_question_tabs_are_built_above_the_recorder(self, built):
        """The 52a3 regression: the question was built after the recorder.

        Component ids are assigned in build order, so the highest slot id being
        below the recorder's is the assertion that the candidate reads the
        question *before* the box they record into.
        """
        _state, _demo, panel = built
        group = panel.groups["senior_backend"]
        last_slot = max(slot.prompt._id for slot in group.slots)
        assert last_slot < panel.answer_recorder._id
        assert panel.groups["ml"].tabs._id < panel.answer_recorder._id

    def test_group_starts_hidden_and_reveals_on_start(self, built):
        """The reveal must survive the real wiring, not just the pure function.

        Drives the actual registered start handler through Gradio's own
        postprocessing, so this covers the output list, the handler and the
        update — everything between the button and the browser.
        """
        state, demo, panel = built
        live = panel.groups["senior_backend"]
        assert live.tabs.visible is False, "group must start hidden"

        start = next(
            bf for bf in demo.fns.values() if getattr(bf, "name", None) == "on_start"
        )
        # the handler must drive exactly the panel's own output list
        assert tuple(start.outputs) == panel.panel_outputs

        updates = asyncio.run(
            demo.postprocess_data(start, start.fn("senior_backend"), None)
        )
        at = start.outputs.index(live.tabs)
        assert updates[at] == {"visible": True, "selected": 0, "__type__": "update"}
        assert state.session is not None
        assert state.session.role == "senior_backend"

    def test_starting_reveals_only_the_chosen_role(self, built):
        """The other role's group stays hidden, so a slot is never a phantom."""
        _state, demo, panel = built
        start = next(
            bf for bf in demo.fns.values() if getattr(bf, "name", None) == "on_start"
        )
        updates = asyncio.run(
            demo.postprocess_data(start, start.fn("ml"), None)
        )
        assert updates[start.outputs.index(panel.groups["ml"].tabs)]["visible"] is True
        assert updates[start.outputs.index(panel.groups["senior_backend"].tabs)]["visible"] is False

    def test_prompt_is_not_also_printed_by_the_chrome(self, built):
        """No double-printed question: the chrome shows status, not the prompt."""
        _state, demo, panel = built
        start = next(
            bf for bf in demo.fns.values() if getattr(bf, "name", None) == "on_start"
        )
        updates = asyncio.run(
            demo.postprocess_data(start, start.fn("senior_backend"), None)
        )
        chrome_status = updates[start.outputs.index(panel.panel_outputs[0])]
        assert "rate limiter" not in str(chrome_status)
