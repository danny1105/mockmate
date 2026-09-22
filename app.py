"""MockMate — Gradio entrypoint (UI + interview flow).
Run:  python app.py"""

import gradio as gr


def build_app() -> gr.Blocks:
    """Construct the MockMate UI without launching it (kept separate for tests)."""
    with gr.Blocks(title="MockMate") as demo:
        gr.Markdown("# MockMate\nPersonal interview-prep tool — coming soon.")
        gr.Textbox(label="Placeholder", placeholder="Interview UI arrives in Epic 1 / Story 3.")
    return demo


def main() -> None:
    build_app().launch()


if __name__ == "__main__":
    main()
