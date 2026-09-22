"""Tests for the Gradio app shell (build only — never launch in tests)."""

import gradio as gr

from app import build_app
from mockmate.ui.tabs import INTERVIEW_LABEL, RESULTS_LABEL


def test_build_app_returns_blocks():
    demo = build_app()
    assert isinstance(demo, gr.Blocks)


def test_build_app_has_interview_and_results_tabs():
    demo = build_app()

    tab_groups = [child for child in demo.children if isinstance(child, gr.Tabs)]
    assert len(tab_groups) == 1

    labels = [tab.label for tab in tab_groups[0].children if isinstance(tab, gr.Tab)]
    assert labels == [INTERVIEW_LABEL, RESULTS_LABEL]
