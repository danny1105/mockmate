"""Epic 1 / Story 3 + Epic 2 / Story 10 + Epic 3 / Story 14b + Epic 4 / Story 21: app shell tabs.

Navigation is Gradio's native tab bar; no programmatic routing exists yet.
The Interview tab's contents (role picker, question card, countdown timer,
next/skip — Epic 2 / Story 8) live in ``mockmate.ui.interview_panel``; the
Results body (Story 10's post-session summary, Story 14b's playback of the
recorded segments, Story 21's delivery-analysis section) lives in
``mockmate.ui.results_panel``. This module stays the shell: it owns the Tab
wrappers, labels, and the wiring between the injected live
:class:`~mockmate.ui.interview_panel.InterviewUIState` and both panels — the
Results body re-renders from the shared session every time its tab is
selected, and picking an answer in the playback selector loads that segment's
audio/video into the players.

Story 21: selecting Results renders the body with the question bank (so the
analysis sections label each answer with its prompt) and starts the panel's
poll ``gr.Timer`` while voice analysis is still running; its tick repaints the
same outputs, deactivating itself once ``session.results`` is complete.
"""

from __future__ import annotations

import gradio as gr

from mockmate.interview.questions import QuestionBank
from mockmate.ui.interview_panel import InterviewUIState, interview_panel
from mockmate.ui.results_panel import (
    analysis_pending,
    answer_choices,
    playback_view,
    results_markdown,
    results_panel,
    to_playback_outputs,
)

INTERVIEW_LABEL = "Interview"
RESULTS_LABEL = "Results"


def interview_tab(state: InterviewUIState) -> gr.Tab:
    """Interview tab — Story 8's question-presentation panel inside the shell tab."""
    with gr.Tab(INTERVIEW_LABEL, id=INTERVIEW_LABEL) as tab:
        gr.Markdown("# Interview")
        interview_panel(state)
    return tab


def results_tab(state: InterviewUIState, bank: QuestionBank | None = None) -> gr.Tab:
    """Results panel — summary + playback + Story 21's delivery analysis.

    ``bank`` defaults to the on-disk question bank (loaded once) so the
    playback selector and analysis sections label each answer with its prompt.
    """
    bank = bank or QuestionBank.load_from_dir()
    with gr.Tab(RESULTS_LABEL, id=RESULTS_LABEL) as tab:
        gr.Markdown("# Results")
        panel = results_panel()

        def on_select() -> tuple:
            """Re-render summary + analysis and load playback for the default answer."""
            choices, value = answer_choices(state.session, bank)
            view = playback_view(state.session, value, bank)
            return (
                results_markdown(state.session, bank),
                gr.update(choices=choices, value=value),
                *to_playback_outputs(view),
                gr.Timer(active=analysis_pending(state.session)),
            )

        def on_tick() -> tuple:
            """Story 21: repaint while background voice analysis runs, then stop."""
            return on_select()

        def on_pick(index: int | None) -> tuple:
            return to_playback_outputs(playback_view(state.session, index, bank))

        tab.select(on_select, inputs=None, outputs=list(panel.outputs))
        panel.selector.change(on_pick, inputs=panel.selector, outputs=list(panel.playback_outputs))
        panel.timer.tick(on_tick, inputs=None, outputs=list(panel.outputs))
    return tab
