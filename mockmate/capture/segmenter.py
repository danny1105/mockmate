"""Epic 3 / Story 13: per-answer segmentation — the processing unit.

Turns each Story 12 :class:`~mockmate.models.RawClip` into a persisted
:class:`~mockmate.models.AnswerMeta` on the session, normalizing to the
``mockmate.storage`` suffixes (``.wav`` + ``.mp4``) through the
``capture/convert.py`` ffmpeg seam:

- :func:`segment_current_answer` — convert + persist the clip anchored to the
  current boundary (``session.current_question_id``). Call it at the answer
  boundary (the candidate pressing Next): each answer's segment lands on disk
  the moment the candidate moves on, so later per-answer background analysis
  (an Epic 4+ async concern) starts on an answer that is already materialized.
  Skipping (no clip anchored) is a deliberate no-op.
- Segmentation moves a clip from ``session.raw_clips`` (recorded, not yet
  segmented) to ``session.answers`` (segmented, persisted) — a clip is in
  exactly one list at a time.

No analysis happens here — transcription, features, and scoring are Epics 4+.

ffmpeg tolerance: if ffmpeg is unavailable (or normalization fails) the raw
clip is copied into the session folder unchanged and the ``AnswerMeta`` is
flagged ``converted=False`` with an explanatory ``format_note`` — the interview
keeps running, nothing crashes. A vanished source clip, by contrast, is a real
data-loss bug and raises.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from mockmate.capture import convert
from mockmate.capture.recorder import current_question_clip
from mockmate.models import AnswerMeta, RawClip, Session
from mockmate.storage import (
    answer_media_paths,
    answer_meta,
    answer_raw_path,
    create_session_dir,
)

FALLBACK_MISSING_FFMPEG = "ffmpeg not found — kept the raw clip; audio is muxed in the video track"


def segment_current_answer(
    session: Session,
    *,
    root: Path | None = None,
    ffmpeg_bin: str | None = None,
) -> AnswerMeta | None:
    """Segment the clip anchored to the current boundary; ``None`` if none exists.

    Converts the current question's raw clip to ``.wav``+``.mp4`` under the
    session folder, removes it from ``session.raw_clips``, and appends the
    resulting frozen :class:`AnswerMeta` to ``session.answers``. ``ffmpeg_bin``
    is injectable for tests; ``None`` resolves ffmpeg from ``PATH``.
    """
    clip = current_question_clip(session)
    if clip is None:
        return None
    return _segment_clip(session, clip, root=root, ffmpeg_bin=ffmpeg_bin)


def _segment_clip(
    session: Session,
    clip: RawClip,
    *,
    root: Path | None,
    ffmpeg_bin: str | None,
) -> AnswerMeta:
    create_session_dir(session.session_id, root=root)
    resolved = convert.ffmpeg_available(ffmpeg_bin)
    if resolved is not None:
        audio_path, video_path = answer_media_paths(
            session.session_id, clip.answer_id, root=root
        )
        converted = convert.normalize(
            clip.video_path, audio_path, video_path, ffmpeg_bin=resolved
        )
        if converted.converted:
            return _commit(
                session,
                clip,
                meta=answer_meta(
                    session,
                    answer_id=clip.answer_id,
                    question_id=clip.question_id,
                    start_ts=clip.start_ts,
                    end_ts=clip.end_ts,
                    root=root,
                ),
            )
        note = converted.note
    else:
        note = FALLBACK_MISSING_FFMPEG
    return _commit(session, clip, meta=_keep_raw(session, clip, note=note, root=root))


def _keep_raw(session: Session, clip: RawClip, *, note: str, root: Path | None) -> AnswerMeta:
    """Fallback: copy the raw clip into the session folder and flag the segment.

    ``_segment_clip`` has already created the session folder.
    """
    suffix = Path(clip.video_path).suffix or ".webm"
    raw_path = answer_raw_path(
        session.session_id, clip.answer_id, suffix=suffix, root=root
    )
    shutil.copyfile(clip.video_path, raw_path)
    return AnswerMeta(
        answer_id=clip.answer_id,
        question_id=clip.question_id,
        start_ts=clip.start_ts,
        end_ts=clip.end_ts,
        audio_path=str(raw_path),
        video_path=str(raw_path),
        converted=False,
        format_note=note,
    )


def _commit(session: Session, clip: RawClip, *, meta: AnswerMeta) -> AnswerMeta:
    """Drain the clip from ``raw_clips`` into ``session.answers`` with ``meta``."""
    session.raw_clips.remove(clip)
    session.answers.append(meta)
    return meta
