"""Epic 4 / Story 15: faster-whisper transcription tests.

Hermetic: a fake model with a duck-typed ``transcribe()`` stands in for
faster-whisper, so no checkpoint is downloaded and no network is touched. The
fake returns the same named-tuple-ish shape as faster-whisper ``Segment`` /
``info`` objects (attribute access only) — enough to exercise ``_flatten`` and
both entry points end to end.

An optional real-clip smoke test runs only when a ``.wav`` fixture is present
(e.g. a developer's short clip dropped into ``tests/fixtures/``); the repo's
fixtures are gitignored, so CI stays hermetic.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from mockmate.models import AnswerMeta, TranscriptionResult
from mockmate.perception import voice


def fake_segment(text: str, start: float, end: float, words: list[tuple]) -> SimpleNamespace:
    """A faster-whisper-shaped ``Segment``: text + ``.words`` (may be ``None``)."""
    return SimpleNamespace(text=text, start=start, end=end, words=words)


def fake_word(word: str, start: float, end: float, probability: float | None) -> SimpleNamespace:
    return SimpleNamespace(word=word, start=start, end=end, probability=probability)


def fake_info(language: str | None = "en", duration: float | None = 12.0) -> SimpleNamespace:
    return SimpleNamespace(language=language, duration=duration)


class FakeModel:
    """Records the call and returns canned segments. Raises on a missing file."""

    def __init__(self, segments, info=None) -> None:
        self.segments = list(segments)
        self.info = info if info is not None else fake_info()
        self.calls: list[dict] = []

    def transcribe(self, audio_path, *, word_timestamps, language=None):
        self.calls.append(
            {"path": audio_path, "word_timestamps": word_timestamps, "language": language}
        )
        if not Path(audio_path).is_file():
            raise FileNotFoundError(audio_path)
        return iter(self.segments), self.info


def make_meta(tmp_path: Path) -> AnswerMeta:
    return AnswerMeta(
        answer_id="a_001",
        question_id="q_001",
        start_ts=0.0,
        end_ts=12.0,
        audio_path=str(tmp_path / "a_001.wav"),
        video_path=str(tmp_path / "a_001.mp4"),
    )


def write_dummy_wav(tmp_path: Path) -> Path:
    wav = tmp_path / "a_001.wav"
    wav.write_bytes(b"RIFF not really audio")
    return wav


class TestFlatten:
    def test_joins_text_across_segments_with_word_timestamps(self):
        segments = [
            fake_segment(
                " Hello  world ",
                0.0,
                1.0,
                [fake_word(" Hello", 0.0, 0.4, 0.9), fake_word(" world", 0.4, 1.0, 0.8)],
            ),
            fake_segment(" again", 1.0, 2.0, [fake_word(" again", 1.0, 2.0, None)]),
        ]

        result = voice._flatten(segments, fake_info("en", 2.0))

        assert isinstance(result, TranscriptionResult)
        assert result.text == "Hello world again"
        assert result.language == "en"
        assert result.duration == 2.0
        assert [(w.word, w.start, w.end, w.prob) for w in result.words] == [
            ("Hello", 0.0, 0.4, 0.9),
            ("world", 0.4, 1.0, 0.8),
            ("again", 1.0, 2.0, None),
        ]

    def test_empty_speech_yields_empty_transcript(self):
        result = voice._flatten([], fake_info("en", 0.0))

        assert result.text == ""
        assert result.words == []

    def test_segment_with_no_words_is_skipped(self):
        segments = [
            fake_segment("just text", 0.0, 1.0, None),
            fake_segment("worded", 1.0, 1.5, [fake_word("worded", 1.0, 1.5, 0.5)]),
        ]

        result = voice._flatten(segments, fake_info())

        assert result.text == "just text worded"
        assert [w.word for w in result.words] == ["worded"]


class TestTranscribe:
    def test_returns_flattened_transcript_using_fake_model(self, tmp_path):
        wav = write_dummy_wav(tmp_path)
        model = FakeModel(
            [fake_segment("hello", 0.0, 1.0, [fake_word("hello", 0.0, 1.0, 0.7)])]
        )

        result = voice.transcribe(wav, model=model)

        assert result.text == "hello"
        assert result.words[0].prob == 0.7
        assert model.calls[0]["word_timestamps"] is True
        assert model.calls[0]["path"] == str(wav)

    def test_forwards_language_hint(self, tmp_path):
        wav = write_dummy_wav(tmp_path)
        model = FakeModel([])

        voice.transcribe(wav, model=model, language="en")

        assert model.calls[0]["language"] == "en"

    def test_missing_audio_raises_before_invoking_model(self, tmp_path):
        missing = tmp_path / "gone.wav"

        with pytest.raises(FileNotFoundError):
            voice.transcribe(missing, model=FakeModel([]))


class TestTranscribeAnswer:
    def test_returns_copied_answer_meta_with_transcript(self, tmp_path):
        write_dummy_wav(tmp_path)
        meta = make_meta(tmp_path)
        model = FakeModel(
            [fake_segment("hello", 0.0, 1.0, [fake_word("hello", 0.0, 1.0, 0.7)])]
        )

        updated = voice.transcribe_answer(meta, model=model)

        assert updated.transcript is not None
        assert updated.transcript.text == "hello"
        assert updated is not meta  # frozen copy, original untouched
        assert meta.transcript is None
        assert updated.answer_id == meta.answer_id

    def test_unconverted_segment_audio_path_is_transcribed_as_is(self, tmp_path):
        wav = write_dummy_wav(tmp_path)
        meta = AnswerMeta(
            answer_id="a_002",
            question_id="q_001",
            start_ts=0.0,
            end_ts=3.0,
            audio_path=str(wav),
            video_path=str(wav),
            converted=False,
            format_note="ffmpeg not found",
        )
        model = FakeModel([fake_segment("raw", 0.0, 1.0, [fake_word("raw", 0.0, 1.0, 0.9)])])

        updated = voice.transcribe_answer(meta, model=model)

        assert updated.transcript is not None and updated.transcript.text == "raw"
        assert updated.converted is False


class TestDefaultEngine:
    def test_resolves_settings_and_uses_the_cached_engine(self, monkeypatch):
        from mockmate.config import Settings

        engine = object()
        captured: list[tuple[str, str]] = []

        def fake_build(model_size: str, compute_type: str):
            captured.append((model_size, compute_type))
            return engine

        monkeypatch.setattr(voice, "_build_engine", fake_build)
        monkeypatch.setattr(
            voice, "get_settings", lambda: Settings(whisper_model="tiny", whisper_compute="int8")
        )

        first = voice._default_model()

        assert first is engine
        assert captured == [("tiny", "int8")]


@pytest.mark.skipif(
    not list(Path(__file__).parent.joinpath("fixtures").glob("*.wav")),
    reason="no real audio fixture present (dev-only smoke test)",
)
class TestRealClipSmoke:
    def test_real_fixture_transcribes_with_default_settings(self):
        fixture = next(Path(__file__).parent.joinpath("fixtures").glob("*.wav"))

        result = voice.transcribe(fixture)

        assert result.text.strip()
        assert len(result.words) > 0
        assert all(w.end >= w.start for w in result.words)
