"""Tests for the Gradio app shell (build only — never launch in tests)."""


def test_build_app_returns_blocks():
    import gradio as gr

    from app import build_app

    demo = build_app()
    assert isinstance(demo, gr.Blocks)
