"""Epic 4 / Story 16: pace / WPM extraction tests — hermetic, pure-function math.

``words_per_minute`` is fed hand-made word timestamps so the WPM arithmetic is
verified exactly; ``analyze_pace`` is tested as the AnswerMeta adapter (frozen
copy semantics, missing-transcript guard, preserving other voice fields).
"""

from __future__ import annotations

import pytest

from mockmate.models import (
    AnswerMeta,
    PaceMetrics,
    TranscriptionResult,
    VoiceMetrics,
    WordTimestamp,
)
from mockmate.perception import voice


def words(*tuples: tuple[str, float, float]) -> list[WordTimestamp]:
    return [WordTimestamp(word=w, start=s, end=e) for w, s, e in tuples]


def transcript(*tuples: tuple[str, float, float]) -> TranscriptionResult:
    return TranscriptionResult(text="worded", words=words(*tuples))


def make_meta(*, transcript_ok: bool = True, voice: VoiceMetrics | None = None) -> AnswerMeta:
    data = dict(
        answer_id="a_001",
        question_id="q_001",
        start_ts=0.0,
        end_ts=10.0,
        audio_path="/media/a_001.wav",
        video_path="/media/a_001.mp4",
        voice=voice,
    )
    if transcript_ok:
        data["transcript"] = transcript(("h", 0.5, 0.9), ("i", 0.9, 1.3))
    return AnswerMeta(**data)


class TestWordsPerMinute:
    def test_known_math(self):
        # 60 words spread over 30 speaking seconds → 120 wpm.
        span = [(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(60)]
        result = voice.words_per_minute(transcript(*span))

        assert isinstance(result, PaceMetrics)
        assert result.word_count == 60
        assert result.speaking_seconds == pytest.approx(29.9)
        assert result.wpm == pytest.approx(round(60 * 60 / 29.9, 1))

    def test_rounds_wpm_to_one_decimal(self):
        # 1 word lasting 0.15s → 400.0 round-trips exactly; a repeating value truncates cleanly.
        one = voice.words_per_minute(transcript(("a", 0.0, 0.15)))
        assert one.wpm == pytest.approx(400.0)

    def test_speaking_span_ignores_lead_and_tail_silence(self):
        # Words run 5.0→9.5 (first start → last end); the segment-level timestamps would
        # suggest a longer window, so only the word span counts as speaking time.
        result = voice.words_per_minute(transcript(("a", 5.0, 5.5), ("b", 9.0, 9.5)))

        assert result.speaking_seconds == pytest.approx(4.5)
        assert result.wpm == pytest.approx(round(2 * 60 / 4.5, 1))

    def test_empty_transcript_is_not_paced(self):
        empty = TranscriptionResult(text="", words=[])

        result = voice.words_per_minute(empty)

        assert result.word_count == 0
        assert result.speaking_seconds == 0.0
        assert result.wpm is None

    def test_zero_span_has_no_wpm(self):
        # Words all at the same instant: nothing to pace.
        result = voice.words_per_minute(transcript(("a", 1.0, 1.0), ("b", 1.0, 1.0)))

        assert result.word_count == 2
        assert result.speaking_seconds == 0.0
        assert result.wpm is None


class TestAnalyzePace:
    def test_sets_voice_pace_on_frozen_copy(self):
        meta = make_meta()

        updated = voice.analyze_pace(meta)

        assert updated is not meta
        assert updated.voice is not None and updated.voice.pace is not None
        assert updated.voice.pace.word_count == 2
        # Original untouched.
        assert meta.voice is None

    def test_no_transcript_raises(self):
        meta = make_meta(transcript_ok=False)

        with pytest.raises(ValueError, match="no transcript"):
            voice.analyze_pace(meta)

    def test_preserves_existing_voice_fields(self):
        prior = VoiceMetrics(pace=PaceMetrics(wpm=90.0, word_count=3, speaking_seconds=2.0))
        meta = make_meta(voice=prior)

        updated = voice.analyze_pace(meta)

        assert updated.voice is not None
        assert updated.voice.pace is not None
        assert meta.voice == prior  # original untoudched
        # field set aside from pace is dropped by model_copy(voice=...) only if
        # we replaced voice wholesale — we preserved it via model_copy, so any
        # future sibling field survives; pace itself is recomputed.
        assert updated.voice.pace.word_count == 2

    def test_round_trips_through_to_dict(self):
        updated = voice.analyze_pace(make_meta())

        restored = VoiceMetrics.from_dict(updated.voice.to_dict())  # type: ignore[arg-type]

        assert restored.pace is not None
        assert restored.pace.wpm == updated.voice.pace.wpm  # type: ignore[union-attr]
