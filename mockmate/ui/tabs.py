"""Epic 1 / Story 3: the app shell's two top-level tabs — Interview and Results.

Navigation is Gradio's native tab bar; no programmatic routing exists yet.
Add a routing seam only when a story first needs to switch tabs in code
(no premature abstraction, per AGENTS.md). Interview flow and recording
arrive in Epics 2-3; scored results views in Epic 8.
"""

from __future__ import annotations

import gradio as gr

INTERVIEW_LABEL = "Interview"
RESULTS_LABEL = "Results"


def interview_tab() -> gr.Tab:
    """Interview landing panel — empty state until the Epic 2 flow lands."""
    with gr.Tab(INTERVIEW_LABEL, id=INTERVIEW_LABEL) as tab:
        gr.Markdown("# Interview")
        gr.Markdown(
            "Nothing here yet — the interview flow (role picker, question timer, "
            "recording) arrives in Epic 2 and Epic 3."
        )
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
