"""Epic 4 / Story 15: faster-whisper transcription of one answer segment.

This module is the only place that imports faster-whisper; everything later
(Epics 4+ voice analysis, Epic 7 content grading) consumes
:class:`~mockmate.models.TranscriptionResult`, never the library directly.
Swapping the backend (e.g. whisper.cpp / Metal) touches only
:func:`_default_model` — callers depend on ``transcribe()`` /
``transcribe_answer()``, not on WhisperModel.

The model is built from ``Settings.whisper_model`` / ``whisper_compute`` and
cached per process (loading a checkpoint is expensive and wrong per-answer).
On M2 the fast path is CPU + ``int8`` compute — CTranslate2 has no Metal
backend, so we do not pretend it is "accelerated"; ``device="cpu"`` is the
pragmatic default.

Two entry points:

- :func:`transcribe` — pure-ish file→:class:`TranscriptionResult`; takes an
  injectable ``model`` (any object with a duck-typed ``transcribe()``) so
  tests run hermetic without a model download.
- :func:`transcribe_answer` — the segment adapter: reads ``AnswerMeta``'s
  audio, returns an updated copy carrying the transcript.
- :func:`words_per_minute` — pure WPM over a transcript's word timestamps
  (Story 16); no thresholds or judgment.
- :func:`analyze_pace` — the pace adapter: reads ``AnswerMeta.transcript``,
  returns an updated copy with ``voice.pace`` set.

No fillers, pauses, pitch, or scoring here — those are Stories 17–20.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from mockmate.config import get_settings
from mockmate.models import (
    AnswerMeta,
    PaceMetrics,
    TranscriptionResult,
    VoiceMetrics,
    WordTimestamp,
)


def transcribe(
    audio_path: str | Path,
    *,
    model: object | None = None,
    language: str | None = None,
) -> TranscriptionResult:
    """Transcribe ``audio_path`` with word timestamps, flattening whisper segments.

    ``model`` is any object exposing ``transcribe(path, *, word_timestamps=...,
    language=...) -> (segments, info)`` matching faster-whisper's shape; when
    ``None`` the cached default engine (from ``Settings``) is used. ``language``
    pins the spoken language (faster-whisper format, e.g. ``"en"``); ``None``
    auto-detects.

    Raises :class:`FileNotFoundError` when the segment file does not exist —
    a vanished source is a real data-loss bug, same stance as ``segmenter``.
    """

    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"no audio segment to transcribe: {path}")
    engine = _default_model() if model is None else model
    segments, info = engine.transcribe(
        str(path), word_timestamps=True, language=language
    )
    return _flatten(segments, info)


def transcribe_answer(
    meta: AnswerMeta,
    *,
    model: object | None = None,
    language: str | None = None,
) -> AnswerMeta:
    """Transcribe ``meta.audio_path`` and return ``meta`` with ``transcript`` set.

    Does not mutate ``meta`` (frozen): the caller replaces the entry in
    ``session.answers`` with the returned copy.
    """

    transcript = transcribe(meta.audio_path, model=model, language=language)
    return meta.model_copy(update={"transcript": transcript})


def words_per_minute(transcript: TranscriptionResult) -> PaceMetrics:
    """Compute WPM over the transcript's speaking span (Story 16, pure).

    ``word_count`` is the number of timestamped words; ``speaking_seconds`` is
    first-word-start → last-word-end, so lead/tail silence and empty runs do
    not count as speaking time. ``wpm`` is ``word_count * 60 / speaking_seconds``,
    ``None`` when there are no words or the span is empty — extraction only, no
    idea whether the pace is "good" (that is Story 20's rubric scoring).
    """

    if not transcript.words:
        return PaceMetrics(word_count=0, speaking_seconds=0.0)
    first_start = min(word.start for word in transcript.words)
    last_end = max(word.end for word in transcript.words)
    speaking_seconds = max(0.0, last_end - first_start)
    metrics = PaceMetrics(
        word_count=len(transcript.words),
        speaking_seconds=speaking_seconds,
    )
    if speaking_seconds <= 0.0:
        return metrics
    wpm = metrics.word_count * 60.0 / speaking_seconds
    return metrics.model_copy(update={"wpm": round(wpm, 1)})


def analyze_pace(meta: AnswerMeta) -> AnswerMeta:
    """Compute pace from ``meta.transcript`` and return ``meta`` with ``voice.pace`` set.

    Does not mutate ``meta`` (frozen): the caller replaces the entry in
    ``session.answers`` with the returned copy. Existing ``voice`` fields
    (later stories) are preserved.
    """

    if meta.transcript is None:
        raise ValueError(
            "cannot analyze pace: answer has no transcript; run transcribe_answer first"
        )
    pace = words_per_minute(meta.transcript)
    voice = (meta.voice or VoiceMetrics()).model_copy(update={"pace": pace})
    return meta.model_copy(update={"voice": voice})


def _flatten(segments, info) -> TranscriptionResult:
    """Map faster-whisper's ``(segments, info)`` onto the typed output contract."""
    words: list[WordTimestamp] = []
    text_parts: list[str] = []
    for segment in segments:
        if segment.text:
            text_parts.append(" ".join(segment.text.split()))
        for word in segment.words or []:
            words.append(
                WordTimestamp(
                    word=word.word.strip(),
                    start=float(word.start),
                    end=float(word.end),
                    prob=_ratio(word.probability),
                )
            )
    return TranscriptionResult(
        text=" ".join(part for part in text_parts if part),
        language=getattr(info, "language", None),
        duration=getattr(info, "duration", None),
        words=words,
    )


def _ratio(value) -> float | None:
    """Coerce a probability to 0–1 float, tolerating ``None`` from fakes."""
    return None if value is None else float(value)


@lru_cache(maxsize=1)
def _build_engine(model_size: str, compute_type: str):
    """Process-wide engine, cached per (model, compute) pair — one checkpoint load."""
    from faster_whisper import WhisperModel

    return WhisperModel(
        model_size,
        device="cpu",
        compute_type=compute_type,
    )


def _default_model():
    """The engine for the configured ``Settings`` — never hardcoded."""
    settings = get_settings()
    return _build_engine(settings.whisper_model, settings.whisper_compute)
