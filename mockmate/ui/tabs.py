"""Epic 1 / Story 3: the app shell's two top-level tabs — Interview and Results.

Navigation is Gradio's native tab bar; no programmatic routing exists yet.
The Interview tab's contents (role picker, question card, countdown timer,
next/skip — Epic 2 / Story 8) live in ``mockmate.ui.interview_panel``; this
module stays the shell that owns the Tab wrappers and labels. Scored results
views arrive in Epic 8.
"""

from __future__ import annotations

import gradio as gr

from mockmate.ui.interview_panel import interview_panel

INTERVIEW_LABEL = "Interview"
RESULTS_LABEL = "Results"


def interview_tab() -> gr.Tab:
    """Interview tab — Story 8's question-presentation panel inside the shell tab."""
    with gr.Tab(INTERVIEW_LABEL, id=INTERVIEW_LABEL) as tab:
        gr.Markdown("# Interview")
        interview_panel()
    return tab


def results_tab() -> gr.Tab:
    """Results landing panel — empty state until there are sessions to review."""
    with gr.Tab(RESULTS_LABEL, id=RESULTS_LABEL) as tab:
        gr.Markdown("# Results")
        gr.Markdown(
            "No results yet — run an interview first. Per-answer scores, "
            "metrics, and the hiring-manager review will appear here."
        )
    return tab
