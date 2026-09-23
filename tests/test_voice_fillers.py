"""Epic 4 / Story 17: filler-word detection tests — hermetic, pure-function math.

``count_fillers`` is fed hand-made word timestamps so matching, counting, and
rate arithmetic are verified exactly; ``analyze_fillers`` is tested as the
AnswerMeta adapter (frozen copy semantics, missing-transcript guard, preserving
other voice fields).
"""

from __future__ import annotations

import pytest

from mockmate.models import (
    AnswerMeta,
    FillerMetrics,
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


def make_meta(
    *,
    transcript_ok: bool = True,
    voice: VoiceMetrics | None = None,
    tuple_list: list[tuple[str, float, float]] | None = None,
) -> AnswerMeta:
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
        data["transcript"] = transcript(
            *(tuple_list if tuple_list is not None else [("h", 0.5, 0.9), ("i", 0.9, 1.3)])
        )
    return AnswerMeta(**data)


class TestCountFillers:
    def test_counts_single_word_fillers(self):
        result = voice.count_fillers(
            transcript(("um", 0.0, 0.4), ("hello", 0.4, 0.8), ("uh", 0.8, 1.1))
        )

        assert isinstance(result, FillerMetrics)
        assert result.count == 2

    def test_matching_is_case_and_punctuation_tolerant(self):
        result = voice.count_fillers(
            transcript(("UM,", 0.0, 0.4), ("hello", 0.4, 0.8), ("Uh.", 0.8, 1.1))
        )

        assert result.count == 2

    def test_counts_multiph_word_phrases_once(self):
        result = voice.count_fillers(
            transcript(
                ("you", 0.0, 0.3),
                ("know", 0.3, 0.6),
                ("um", 0.6, 0.9),
                ("you", 0.9, 1.2),
                ("know", 1.2, 1.5),
            )
        )

        assert result.count == 3  # you know, um, you know

    def test_overlapping_repeats_count_twice_not_thrice(self):
        # you know you know — windowed, non-overlapping → exactly 2.
        result = voice.count_fillers(
            transcript(
                ("you", 0.0, 0.2),
                ("know", 0.2, 0.4),
                ("you", 0.4, 0.6),
                ("know", 0.6, 0.8),
            )
        )

        assert result.count == 2

    def test_rate_is_over_speaking_span(self):
        # 2 fillers across a 30s span → 4.0 fillers/min.
        result = voice.count_fillers(
            transcript(
                ("um", 5.0, 5.4),
                ("talk", 5.4, 15.0),
                ("uh", 30.0, 30.4),
                ("end", 35.0, 35.5),
            )
        )

        assert result.speaking_seconds == pytest.approx(30.5)
        assert result.rate_per_minute == pytest.approx(round(2 * 60 / 30.5, 1))

    def test_empty_transcript_is_not_rated(self):
        result = voice.count_fillers(TranscriptionResult(text="", words=[]))

        assert result.count == 0
        assert result.speaking_seconds == 0.0
        assert result.rate_per_minute is None

    def test_zero_span_has_no_rate(self):
        result = voice.count_fillers(transcript(("um", 1.0, 1.0)))

        assert result.count == 1
        assert result.speaking_seconds == 0.0
        assert result.rate_per_minute is None

    def test_custom_filler_list_is_respected(self):
        custom = ("um",)
        result = voice.count_fillers(
            transcript(("like", 0.0, 0.4), ("um", 0.4, 0.8), ("well", 0.8, 1.2)),
            fillers=custom,
        )

        assert result.count == 1  # only "um" matched

    def test_default_list_excludes_ambiguous_words(self):
        result = voice.count_fillers(transcript(("like", 0.0, 0.4), ("well", 0.4, 0.8)))

        assert result.count == 0


class TestAnalyzeFillers:
    def test_sets_voice_fillers_on_frozen_copy(self):
        meta = make_meta(tuple_list=[("um", 0.0, 0.4), ("hello", 0.4, 0.8)])

        updated = voice.analyze_fillers(meta)

        assert updated is not meta
        assert updated.voice is not None and updated.voice.fillers is not None
        assert updated.voice.fillers.count == 1
        assert meta.voice is None  # original untouched

    def test_no_transcript_raises(self):
        meta = make_meta(transcript_ok=False)

        with pytest.raises(ValueError, match="no transcript"):
            voice.analyze_fillers(meta)

    def test_preserves_existing_voice_fields(self):
        prior = VoiceMetrics(pace=PaceMetrics(wpm=90.0, word_count=3, speaking_seconds=2.0))
        meta = make_meta(voice=prior, tuple_list=[("uh", 0.0, 0.4)])

        updated = voice.analyze_fillers(meta)

        assert meta.voice == prior  # original untouched
        assert updated.voice is not None
        assert updated.voice.pace == prior.pace  # sibling field preserved
        assert updated.voice.fillers is not None and updated.voice.fillers.count == 1

    def test_round_trips_through_to_dict(self):
        updated = voice.analyze_fillers(make_meta(tuple_list=[("um", 0.0, 0.4)]))

        restored = FillerMetrics.from_dict(updated.voice.fillers.to_dict())  # type: ignore[union-attr]

        assert restored.count == 1
        assert restored.rate_per_minute == updated.voice.fillers.rate_per_minute  # type: ignore[union-attr]
