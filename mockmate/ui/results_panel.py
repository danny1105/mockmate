"""Epic 2 / Story 10 + Epic 3 / Story 14a: the Results tab's post-session summary.

Replaces the Epic 1 "no results yet" placeholder once a session reaches
``COMPLETED``: role, questions answered, total duration, and one row per
recorded answer, rolled up by ``mockmate.interview.summary``. Story 14a
surfaces each segment's duration in the summary. Formatting lives here
(Gradio/Markdown); the count-and-duration logic stays in the domain module.
An absent or still-in-progress session keeps the empty state — no scoring,
metrics, or review before Epics 4–7 exist. The playback players for these
segments arrive in Story 14b.

``results_markdown`` is pure (``Session`` in, string out) so the empty vs.
completed branches are unit-tested without a Blocks context; the panel
builder only creates the component the shell wires up.
"""

from __future__ import annotations

import gradio as gr

from mockmate.interview.summary import SessionSummary, format_duration, summarize
from mockmate.models import Session, SessionStatus

EMPTY_RESULTS = (
    "No results yet — run an interview first. Per-answer scores, "
    "metrics, and the hiring-manager review will appear here."
)


def summary_markdown(summary: SessionSummary) -> str:
    """Render a completed session's summary as Markdown (no scores — Epic 6/7)."""
    duration = (
        "—" if summary.duration_seconds is None else format_duration(summary.duration_seconds)
    )
    lines = [
        "### Session summary",
        f"- **Role:** {summary.role}",
        f"- **Questions answered:** {summary.questions_answered}",
        f"- **Total duration:** {duration}",
    ]
    if summary.segments:
        lines.append("")
        lines.append("**Recorded answers:**")
        for i, segment in enumerate(summary.segments, start=1):
            lines.append(
                f"{i}. {segment.question_id} — {format_duration(segment.duration_seconds)}"
            )
    return "\n".join(lines)


def results_markdown(session: Session | None) -> str:
    """The Results body for ``session``: summary when completed, else the empty state."""
    if session is None or session.status is not SessionStatus.COMPLETED:
        return EMPTY_RESULTS
    return summary_markdown(summarize(session))


def results_panel() -> gr.Markdown:
    """The Results body component — initial value is the empty state."""
    return gr.Markdown(results_markdown(None))
