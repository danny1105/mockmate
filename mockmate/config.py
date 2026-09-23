"""Epic 1 / Story 5: app configuration loaded from environment / ``.env``.

Typed, frozen :class:`Settings` covering the knobs named in ``.env.example`` plus the
Story 4 storage location. Defaults mirror ``.env.example`` so the app runs with no
``.env`` file at all.

Read path:

- :func:`load_settings` — pure: reads from an injectable mapping (unit-testable).
- :func:`get_settings` — cached app accessor: loads ``.env`` via python-dotenv, then
  :func:`load_settings`. Values are referenced by variable name only; nothing is logged.

Scoring thresholds do **not** live here — they belong to ``docs/rubric.md`` and are
loaded by ``scoring/rubric.py`` (Story 29).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    """Immutable app configuration. One instance per process (see :func:`get_settings`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Whisper (Epic 4)
    whisper_model: str = "small"
    whisper_compute: str = "int8"

    # Video (Epic 5)
    video_sample_fps: int = Field(default=5, ge=1, description="sample rate; never every frame")
    body_landmarker_model: Path = Field(
        default=Path("models/holistic_landmarker.task"),
        description="MediaPipe Tasks-API HolisticLandmarker asset (gitignored; download once)",
    )

    # Scoring (Epic 6) — paths/level only, never thresholds
    rubric_path: Path = Path("docs/rubric.md")
    target_level: str = "senior_backend"

    # LLM (Epic 7)
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # Storage (Story 4)
    recordings_root: Path = Path("data/recordings")

    # Question bank (Story 6)
    questions_root: Path = Path("data/questions")


_ENV_FIELDS: tuple[str, ...] = (
    "whisper_model",
    "whisper_compute",
    "video_sample_fps",
    "body_landmarker_model",
    "rubric_path",
    "target_level",
    "ollama_host",
    "ollama_model",
    "recordings_root",
    "questions_root",
)


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build ``Settings`` from ``env`` (defaults to ``os.environ``); unset vars fall back."""
    env = os.environ if env is None else env
    raw = {name: env[name.upper()] for name in _ENV_FIELDS if name.upper() in env}
    return Settings.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings: load ``.env`` (if present), then :func:`load_settings`."""
    load_dotenv()
    return load_settings()
