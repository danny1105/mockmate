"""Epic 4 / Story 18: pause-extraction tests — hermetic, pure-function math.

``measure_pauses`` is fed hand-made word timestamps so gap arithmetic and the
pause floor are verified exactly; ``analyze_pauses`` is tested as the
AnswerMeta adapter (frozen copy semantics, missing-transcript guard,
preserving other voice fields).
"""

from __future__ import annotations

import pytest

from mockmate.models import (
    AnswerMeta,
    FillerMetrics,
    PaceMetrics,
    PauseMetrics,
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


class TestMeasurePauses:
    def test_known_gap_math(self):
        # Gaps: 0.5, 0.0, 1.0, 0.0, 0.4 → at/above 0.25 floor: 0.5, 1.0, 0.4.
        result = voice.measure_pauses(
            transcript(
                ("a", 0.0, 0.5),
                ("b", 1.0, 1.3),
                ("c", 1.3, 1.6),
                ("d", 2.6, 3.0),
                ("e", 3.0, 3.2),
                ("f", 3.6, 3.9),
            )
        )

        assert isinstance(result, PauseMetrics)
        assert result.count == 3
        assert result.total_seconds == pytest.approx(1.9)
        assert result.longest_seconds == pytest.approx(1.0)

    def test_sub_floor_gaps_are_not_pauses(self):
        result = voice.measure_pauses(
            transcript(("a", 0.0, 0.4), ("b", 0.5, 0.9), ("c", 1.1, 1.5))
        )

        assert result.count == 0
        assert result.total_seconds == 0.0
        assert result.longest_seconds == 0.0

    def test_gap_exactly_at_floor_counts(self):
        result = voice.measure_pauses(transcript(("a", 0.0, 0.4), ("b", 0.65, 1.0)))

        assert result.count == 1
        assert result.total_seconds == pytest.approx(0.25)

    def test_custom_floor_is_respected(self):
        # Default floor sees two pauses (0.5, 1.0); a 0.75 floor keeps only 1.0.
        sample = transcript(("a", 0.0, 0.5), ("b", 1.0, 1.4), ("c", 2.4, 2.8))

        default = voice.measure_pauses(sample)
        strict = voice.measure_pauses(sample, min_gap_seconds=0.75)

        assert default.count == 2
        assert strict.count == 1
        assert strict.longest_seconds == pytest.approx(1.0)

    def test_unsorted_words_are_measured_in_order(self):
        result = voice.measure_pauses(
            transcript(("b", 1.0, 1.4), ("a", 0.0, 0.5), ("c", 3.0, 3.4))
        )

        assert result.count == 2
        assert result.total_seconds == pytest.approx(2.1)

    def test_lead_and_tail_silence_are_excluded(self):
        # Words run 10.0→12.5; anything before 10.0 / after 12.5 is not a pause.
        result = voice.measure_pauses(transcript(("a", 10.0, 10.5), ("b", 12.0, 12.5)))

        assert result.count == 1
        assert result.total_seconds == pytest.approx(1.5)
        assert result.longest_seconds == pytest.approx(1.5)

    def test_overlapping_words_do_not_pause(self):
        result = voice.measure_pauses(transcript(("a", 0.0, 1.0), ("b", 0.5, 1.5)))

        assert result.count == 0
        assert result.total_seconds == 0.0

    def test_empty_transcript_has_no_pauses(self):
        result = voice.measure_pauses(TranscriptionResult(text="", words=[]))

        assert result.count == 0
        assert result.total_seconds == 0.0
        assert result.longest_seconds == 0.0

    def test_single_word_has_no_gaps(self):
        result = voice.measure_pauses(transcript(("only", 0.0, 0.8)))

        assert result.count == 0
        assert result.total_seconds == 0.0
        assert result.longest_seconds == 0.0


class TestAnalyzePauses:
    def test_sets_voice_pauses_on_frozen_copy(self):
        meta = make_meta(tuple_list=[("a", 0.0, 0.5), ("b", 1.0, 1.5)])

        updated = voice.analyze_pauses(meta)

        assert updated is not meta
        assert updated.voice is not None and updated.voice.pauses is not None
        assert updated.voice.pauses.count == 1
        assert meta.voice is None  # original untouched

    def test_no_transcript_raises(self):
        meta = make_meta(transcript_ok=False)

        with pytest.raises(ValueError, match="no transcript"):
            voice.analyze_pauses(meta)

    def test_preserves_existing_voice_fields(self):
        prior = VoiceMetrics(
            pace=PaceMetrics(wpm=90.0, word_count=3, speaking_seconds=2.0),
            fillers=FillerMetrics(count=1, rate_per_minute=30.0, speaking_seconds=2.0),
        )
        meta = make_meta(voice=prior, tuple_list=[("a", 0.0, 0.5), ("b", 1.0, 1.5)])

        updated = voice.analyze_pauses(meta)

        assert meta.voice == prior  # original untouched
        assert updated.voice is not None
        assert updated.voice.pace == prior.pace  # sibling field preserved
        assert updated.voice.fillers == prior.fillers  # sibling field preserved
        assert updated.voice.pauses is not None and updated.voice.pauses.count == 1

    def test_round_trips_through_to_dict(self):
        updated = voice.analyze_pauses(make_meta(tuple_list=[("a", 0.0, 0.5), ("b", 2.0, 2.3)]))

        restored = PauseMetrics.from_dict(updated.voice.pauses.to_dict())  # type: ignore[union-attr]

        assert restored.count == 1
        assert restored.total_seconds == updated.voice.pauses.total_seconds  # type: ignore[union-attr]
        assert restored.longest_seconds == updated.voice.pauses.longest_seconds  # type: ignore[union-attr]
