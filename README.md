# MockMate

Personal interview-preparation tool. Runs a mock interview, records each answer, and reviews
delivery (body language + voice) and content in the voice of a hiring engineering manager.

**Free, local-first, runs on Apple Silicon (M2 Pro).** Python + Gradio, faster-whisper,
MediaPipe, and a local LLM via Ollama (later).

## Start here
- `AGENTS.md` — project brief (the AI agent reads this first).
- `docs/epics.md` — full backlog, ordered.
- `docs/rubric.md` — scoring rubric (single source of truth for thresholds).

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python app.py
```

## Building with OpenCode
Work one story at a time:
> "Read docs/epics.md. Implement Epic 1, Story 1. Follow AGENTS.md. Plan first."
