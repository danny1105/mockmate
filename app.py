"""MockMate — Gradio entrypoint (UI + interview flow).
Run:  python app.py"""

import gradio as gr

from mockmate.ui.interview_panel import InterviewUIState
from mockmate.ui.tabs import interview_tab, results_tab


def build_app() -> gr.Blocks:
    """Construct the MockMate UI without launching it (kept separate for tests)."""
    state = InterviewUIState()  # one live session shared by both tabs (Story 10)
    with gr.Blocks(title="MockMate") as demo:
        gr.Markdown("# MockMate\nPersonal interview-prep tool.")
        with gr.Tabs():
            interview_tab(state)
            results_tab(state)
    return demo


def main() -> None:
    build_app().launch()


if __name__ == "__main__":
    main()
