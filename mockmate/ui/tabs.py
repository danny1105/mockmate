"""Epic 1 / Story 3 + Epic 2 / Story 10: the app shell's two top-level tabs.

Navigation is Gradio's native tab bar; no programmatic routing exists yet.
The Interview tab's contents (role picker, question card, countdown timer,
next/skip — Epic 2 / Story 8) live in ``mockmate.ui.interview_panel``; the
Results body (Story 10's post-session summary or its empty state) lives in
``mockmate.ui.results_panel``. This module stays the shell: it owns the Tab
wrappers, labels, and the wiring between the injected live
:class:`~mockmate.ui.interview_panel.InterviewUIState` and both panels —
the Results body re-renders from the shared session every time its tab is
selected. Scored results views arrive in Epic 8.
"""

from __future__ import annotations

import gradio as gr

from mockmate.ui.interview_panel import InterviewUIState, interview_panel
from mockmate.ui.results_panel import results_markdown, results_panel

INTERVIEW_LABEL = "Interview"
RESULTS_LABEL = "Results"


def interview_tab(state: InterviewUIState) -> gr.Tab:
    """Interview tab — Story 8's question-presentation panel inside the shell tab."""
    with gr.Tab(INTERVIEW_LABEL, id=INTERVIEW_LABEL) as tab:
        gr.Markdown("# Interview")
        interview_panel(state)
    return tab


def results_tab(state: InterviewUIState) -> gr.Tab:
    """Results landing panel — empty state until a session completes (Story 10)."""
    with gr.Tab(RESULTS_LABEL, id=RESULTS_LABEL) as tab:
        gr.Markdown("# Results")
        body = results_panel()
        tab.select(
            lambda: results_markdown(state.session),
            inputs=None,
            outputs=[body],
        )
    return tab
