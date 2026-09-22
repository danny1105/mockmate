"""Epic 1 / Story 4: local storage layout for per-answer media segments.

Layout::

    data/recordings/
      <session_id>/
        <answer_id>.wav    # audio segment
        <answer_id>.mp4    # video segment

Pure path-resolution helpers: every function takes an injectable ``root`` (defaults to
``settings.recordings_root`` from ``mockmate.config``, i.e. ``RECORDINGS_ROOT`` in
``.env``) so tests run against a temp dir. Ids are validated as single path
components — no traversal outside the session folder.

Media suffixes are constants here so a format change (or a Gradio-capture conversion,
to be confirmed in Epic 3) touches one place.
"""

from __future__ import annotations

from pathlib import Path

from mockmate.config import get_settings
from mockmate.models import AnswerMeta, Session

AUDIO_SUFFIX = ".wav"
VIDEO_SUFFIX = ".mp4"


def _resolve_root(root: Path | None) -> Path:
    """Fall back to config when the caller does not inject a root."""
    return get_settings().recordings_root if root is None else root


def _safe_component(name: str, kind: str) -> str:
    """Validate ``name`` as a single path component; raise if it can escape its parent."""
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"invalid {kind} id {name!r}: must be a single path component")
    return name


def session_dir(session_id: str, *, root: Path | None = None) -> Path:
    """Resolve (without creating) the folder for one session under ``root``."""
    return _resolve_root(root) / _safe_component(session_id, "session")


def create_session_dir(session_id: str, *, root: Path | None = None) -> Path:
    """Create and return the session folder (idempotent)."""
    path = session_dir(session_id, root=root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def answer_media_paths(
    session_id: str, answer_id: str, *, root: Path | None = None
) -> tuple[Path, Path]:
    """Resolve the audio and video segment paths for one answer."""
    session = session_dir(session_id, root=root)
    answer = _safe_component(answer_id, "answer")
    return session / f"{answer}{AUDIO_SUFFIX}", session / f"{answer}{VIDEO_SUFFIX}"


def answer_raw_path(
    session_id: str,
    answer_id: str,
    *,
    suffix: str,
    root: Path | None = None,
) -> Path:
    """Fallback destination for an unconverted clip kept in its raw format.

    Story 13 uses this when ffmpeg is unavailable/failed: the raw clip is
    copied here unchanged (``<answer_id><suffix>``) and the segment is flagged
    ``converted=False``. ``suffix`` is the raw file's own extension (e.g.
    ``.webm``), validated as a single path component.
    """
    session = session_dir(session_id, root=root)
    answer = _safe_component(answer_id, "answer")
    marked = _safe_component(suffix, "suffix")
    return session / f"{answer}{marked}"


def answer_meta(
    session: Session,
    *,
    answer_id: str,
    question_id: str,
    start_ts: float,
    end_ts: float,
    converted: bool = True,
    format_note: str | None = None,
    root: Path | None = None,
) -> AnswerMeta:
    """Create the session folder and return a frozen ``AnswerMeta`` with resolved paths.

    Does not mutate ``session`` — the caller decides when to append to ``session.answers``.
    """
    create_session_dir(session.session_id, root=root)
    audio_path, video_path = answer_media_paths(
        session.session_id, answer_id, root=root
    )
    return AnswerMeta(
        answer_id=answer_id,
        question_id=question_id,
        start_ts=start_ts,
        end_ts=end_ts,
        audio_path=str(audio_path),
        video_path=str(video_path),
        converted=converted,
        format_note=format_note,
    )
