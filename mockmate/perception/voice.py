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
- :func:`speaking_seconds` — the shared speaking-span primitive (Story 16/17):
  first word start → last word end; used as the denominator for both WPM and
  filler rate so the two rates are definitionally identical.
- :func:`count_fillers` — pure filler detection over a transcript's words
  (Story 17); no thresholds or judgment.
- :func:`analyze_fillers` — the filler adapter: reads ``AnswerMeta.transcript``,
  returns an updated copy with ``voice.fillers`` set.
- :func:`measure_pauses` — pure pause extraction from the gaps between a
  transcript's consecutive word timestamps (Story 18); no judgment about
  whether pauses are "too long".
- :func:`analyze_pauses` — the pause adapter: reads ``AnswerMeta.transcript``,
  returns an updated copy with ``voice.pauses`` set.
- :func:`measure_pitch_energy` — waveform pitch (F0) + energy (RMS) stats read
  straight from an answer's ``.wav`` with librosa (Story 19); measurement only,
  no judgment about whether energy/pitch is "good".
- :func:`analyze_pitch_energy` — the pitch/energy adapter: reads
  ``AnswerMeta.audio_path`` (no transcript needed), returns an updated copy with
  ``voice.pitch_energy`` set.

No scoring here — that is Story 20.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from mockmate.config import get_settings
from mockmate.models import (
    AnswerMeta,
    FillerMetrics,
    PaceMetrics,
    PauseMetrics,
    PitchEnergyMetrics,
    TranscriptionResult,
    VoiceMetrics,
    WordTimestamp,
)

if TYPE_CHECKING:
    import numpy as np

# Conservative default fillers: single- and multi-word utterances people lean on
# while thinking. Deliberately excludes ambiguous words ("like", "well",
# "actually", "literally") that are often legitimate — false positives on those
# would corrupt the measurement more than undercounting discrete fillers.
DEFAULT_FILLERS: tuple[str, ...] = (
    "um",
    "uh",
    "er",
    "ah",
    "hmm",
    "you know",
    "i mean",
    "kind of",
    "sort of",
)

# Smallest inter-word silence that counts as a pause. This is a *measurement*
# floor — it separates speech micro-gaps (whisper's typical sub-0.25s word
# spacing) from real pauses. It is not a scoring threshold; whether a pause is
# "too long" is Story 20's job, reading the rubric's ``silence_flag_seconds``.
DEFAULT_MIN_PAUSE_SECONDS: float = 0.25

# Measurement parameters for the waveform analysis (Story 19) — extractor
# defaults like DEFAULT_MIN_PAUSE_SECONDS, not scoring thresholds (those live in
# docs/rubric.md and are applied in Story 20).
DEFAULT_SAMPLE_RATE: int = 22050  # resample to a fixed rate so measurement is format-independent
DEFAULT_VOICE_FMIN_HZ: float = 75.0  # lower bound of the human vocal band
DEFAULT_VOICE_FMAX_HZ: float = 600.0  # upper bound of the human vocal band
DEFAULT_FRAME_LENGTH: int = 2048
DEFAULT_HOP_LENGTH: int = 512
DEFAULT_VOICED_THRESHOLD: float = 0.6  # pyin voiced-probability gate for pitch frames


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

    ``word_count`` is the number of timestamped words; the speaking span is
    first-word-start → last-word-end (see :func:`speaking_seconds`), so lead/tail
    silence and empty runs do not count as speaking time. ``wpm`` is
    ``word_count * 60 / speaking_seconds``, ``None`` when there are no words or
    the span is empty — extraction only, no idea whether the pace is "good"
    (that is Story 20's rubric scoring).
    """

    if not transcript.words:
        return PaceMetrics(word_count=0, speaking_seconds=0.0)
    span = speaking_seconds(transcript)
    metrics = PaceMetrics(word_count=len(transcript.words), speaking_seconds=span)
    if span <= 0.0:
        return metrics
    wpm = metrics.word_count * 60.0 / span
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


def speaking_seconds(transcript: TranscriptionResult) -> float:
    """Speaking-span of a transcript: first word start → last word end (seconds).

    Shared by WPM (Story 16) and filler rate (Story 17) so both rates divide by
    the exact same span. Returns ``0.0`` for empty transcripts or words that
    share a single instant — nothing to pace, no division-by-zero.
    """

    if not transcript.words:
        return 0.0
    first_start = min(word.start for word in transcript.words)
    last_end = max(word.end for word in transcript.words)
    return max(0.0, last_end - first_start)


def count_fillers(
    transcript: TranscriptionResult,
    *,
    fillers: tuple[str, ...] = DEFAULT_FILLERS,
) -> FillerMetrics:
    """Detect fillers in ``transcript`` and return count + rate (Story 17, pure).

    Words are normalized (punctuation stripped, lowercased) and scanned with
    non-overlapping windows matched against each filler phrase, so multi-word
    fillers ("you know") count once and overlapping repeats ("you know you know")
    count twice, not three times. ``rate_per_minute`` is over :func:`speaking_seconds`,
    ``None`` when there are no words or the span is empty — measurement only, no
    idea whether the rate is "too high" (that is Story 20's rubric scoring).
    """

    normalized = [_normalize(word.word) for word in transcript.words]
    phrases = [tuple(filler.split()) for filler in fillers if filler.split()]
    count = _count_phrase_matches(normalized, phrases)
    span = speaking_seconds(transcript)
    metrics = FillerMetrics(count=count, speaking_seconds=span)
    if count and span > 0.0:
        rate = count * 60.0 / span
        return metrics.model_copy(update={"rate_per_minute": round(rate, 1)})
    return metrics


def analyze_fillers(
    meta: AnswerMeta,
    *,
    fillers: tuple[str, ...] = DEFAULT_FILLERS,
) -> AnswerMeta:
    """Detect fillers in ``meta.transcript`` and return ``meta`` with ``voice.fillers`` set.

    Does not mutate ``meta`` (frozen): the caller replaces the entry in
    ``session.answers`` with the returned copy. Existing ``voice`` fields
    (later stories) are preserved.
    """

    if meta.transcript is None:
        raise ValueError(
            "cannot analyze fillers: answer has no transcript; run transcribe_answer first"
        )
    filler_metrics = count_fillers(meta.transcript, fillers=fillers)
    voice = (meta.voice or VoiceMetrics()).model_copy(update={"fillers": filler_metrics})
    return meta.model_copy(update={"voice": voice})


def measure_pauses(
    transcript: TranscriptionResult,
    *,
    min_gap_seconds: float = DEFAULT_MIN_PAUSE_SECONDS,
) -> PauseMetrics:
    """Measure pauses from gaps between consecutive words (Story 18, pure).

    Words are sorted chronologically first (whisper emits them in order, but
    sorting keeps the math honest against surprises), then each gap
    ``next.start - prev.end`` between neighbours is measured. A gap at or above
    ``min_gap_seconds`` counts as a pause: ``count`` is how many qualify,
    ``total_seconds`` their sum, ``longest_seconds`` the largest single gap.
    Lead/tail silence before the first and after the last word, and
    zero/overlapping gaps, never count — the answer's outer silence is not a
    judged pause here. Measurement only, no idea whether any pause is "too
    long" (that is Story 20's rubric scoring, ``silence_flag_seconds``).
    """

    ordered = sorted(transcript.words, key=lambda word: (word.start, word.end))
    gaps = [
        next_word.start - prev_word.end
        for prev_word, next_word in zip(ordered, ordered[1:])
    ]
    pauses = [gap for gap in gaps if gap >= min_gap_seconds]
    return PauseMetrics(
        count=len(pauses),
        total_seconds=sum(pauses),
        longest_seconds=max(pauses) if pauses else 0.0,
    )


def analyze_pauses(
    meta: AnswerMeta,
    *,
    min_gap_seconds: float = DEFAULT_MIN_PAUSE_SECONDS,
) -> AnswerMeta:
    """Measure pauses in ``meta.transcript`` and return ``meta`` with ``voice.pauses`` set.

    Does not mutate ``meta`` (frozen): the caller replaces the entry in
    ``session.answers`` with the returned copy. Existing ``voice`` fields
    (earlier stories) are preserved.
    """

    if meta.transcript is None:
        raise ValueError(
            "cannot analyze pauses: answer has no transcript; run transcribe_answer first"
        )
    pauses = measure_pauses(meta.transcript, min_gap_seconds=min_gap_seconds)
    voice = (meta.voice or VoiceMetrics()).model_copy(update={"pauses": pauses})
    return meta.model_copy(update={"voice": voice})


def measure_pitch_energy(
    audio_path: str | Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    fmin_hz: float = DEFAULT_VOICE_FMIN_HZ,
    fmax_hz: float = DEFAULT_VOICE_FMAX_HZ,
    frame_length: int = DEFAULT_FRAME_LENGTH,
    hop_length: int = DEFAULT_HOP_LENGTH,
    voiced_threshold: float = DEFAULT_VOICED_THRESHOLD,
) -> PitchEnergyMetrics:
    """Extract pitch (F0) + energy (RMS) statistics from ``audio_path`` (Story 19, pure).

    The one voice metric that works on the waveform, not the words: reads the
    answer's ``.wav`` directly. F0 comes from ``librosa.pyin``, energy from
    ``librosa.feature.rms`` over the same frame grid. Pitch stats cover voiced
    frames only (``voiced_prob >= voiced_threshold``) and are ``None`` when
    nothing is voiced — measurement, not judgment. The energy halves split the
    frame array by index (first 50% vs second 50%) so Story 20 can apply the
    rubric's ``energy_dropoff_flag`` comparison directly; the ratio of the two
    halves is ``None`` when half1 is ~0 or half2 is empty (nothing to compare).

    librosa is imported lazily — the only heavyweight pull in this module,
    matching the faster-whisper lazy-import pattern.

    Raises :class:`FileNotFoundError` when the segment file does not exist — a
    vanished source is a real data-loss bug, same stance as ``transcribe``.
    """

    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"no audio segment to analyze: {path}")

    import librosa
    import numpy as np

    y, sr = librosa.load(str(path), sr=sample_rate, mono=True)
    if y.size == 0:
        return PitchEnergyMetrics()

    f0, voiced_prob = _pitch_track(y, sr, fmin_hz, fmax_hz, frame_length, hop_length)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]

    frame_seconds = hop_length / sr
    voiced = np.isfinite(f0) & (voiced_prob >= voiced_threshold)
    pitch_frames = f0[voiced]
    voiced_seconds = float(pitch_frames.size) * frame_seconds
    pitch_mean = round(float(pitch_frames.mean()), 1) if pitch_frames.size else None
    pitch_std = round(float(pitch_frames.std()), 1) if pitch_frames.size else None

    n_frames = int(rms.size)
    mean = round(float(rms.mean()), 4) if n_frames else 0.0
    std = round(float(rms.std()), 4) if n_frames else 0.0
    split = n_frames // 2
    half1 = rms[:split]
    half2 = rms[split:]
    half1_mean = round(float(half1.mean()), 4) if half1.size else None
    half2_mean = round(float(half2.mean()), 4) if half2.size else None
    ratio = (
        round(float(half2_mean / half1_mean), 3)
        if half1_mean is not None and half1_mean > 0.0 and half2_mean is not None
        else None
    )

    return PitchEnergyMetrics(
        duration_seconds=round(float(len(y)) / sr, 3),
        pitch_mean_hz=pitch_mean,
        pitch_std_hz=pitch_std,
        pitch_voiced_seconds=round(voiced_seconds, 3),
        energy_mean_rms=mean,
        energy_std_rms=std,
        energy_half1_rms=half1_mean,
        energy_half2_rms=half2_mean,
        energy_half2_over_half1=ratio,
    )


def analyze_pitch_energy(meta: AnswerMeta) -> AnswerMeta:
    """Extract pitch/energy from ``meta.audio_path`` and set ``voice.pitch_energy``.

    Reads the waveform directly — the one voice metric that does not depend on
    a transcript. Does not mutate ``meta`` (frozen): the caller replaces the
    entry in ``session.answers`` with the returned copy. Existing ``voice``
    fields (earlier stories) are preserved.
    """

    metrics = measure_pitch_energy(meta.audio_path)
    voice = (meta.voice or VoiceMetrics()).model_copy(update={"pitch_energy": metrics})
    return meta.model_copy(update={"voice": voice})


def _pitch_track(
    y: np.ndarray,
    sr: int,
    fmin_hz: float,
    fmax_hz: float,
    frame_length: int,
    hop_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``librosa.pyin`` and return ``(f0, voiced_prob)`` frame arrays."""
    import librosa

    f0, _voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=fmin_hz,
        fmax=fmax_hz,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    return f0, voiced_prob


def _normalize(word: str) -> str:
    """Lowercase and strip punctuation from a word token for matching."""
    return word.strip(".,!?;:").lower()


def _count_phrase_matches(words: list[str], phrases: list[tuple[str, ...]]) -> int:
    """Count non-overlapping phrase occurrences in a normalized word list."""
    count = 0
    i = 0
    while i < len(words):
        for phrase in phrases:
            if words[i : i + len(phrase)] == list(phrase):
                count += 1
                i += len(phrase)
                break
        else:
            i += 1
    return count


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
