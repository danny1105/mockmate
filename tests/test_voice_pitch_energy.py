"""Epic 4 / Story 19: pitch + energy extraction tests — hermetic, synthetic tones.

``measure_pitch_energy`` is fed tiny synthesized ``.wav`` files (sine tones,
silence, loud→quiet two-part clips) so the F0/RMS math is verified exactly;
``analyze_pitch_energy`` is tested as the AnswerMeta adapter (frozen copy
semantics, missing-file guard, working without a transcript, preserving other
voice fields).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mockmate.models import (
    AnswerMeta,
    FillerMetrics,
    PaceMetrics,
    PauseMetrics,
    PitchEnergyMetrics,
    VoiceMetrics,
)
from mockmate.perception import voice

SR = 22050


def tone(
    freq: float,
    seconds: float,
    *,
    sr: int = SR,
    amplitude: float = 0.5,
) -> np.ndarray:
    """A sine tone of ``freq`` Hz for ``seconds`` at ``amplitude`` (RMS = A/sqrt(2))."""
    t = np.arange(int(seconds * sr)) / sr
    return amplitude * np.sin(2 * np.pi * freq * t)


def make_meta(
    tmp_path: Path,
    *,
    samples: np.ndarray,
    voice: VoiceMetrics | None = None,
) -> AnswerMeta:
    audio = tmp_path / "answer.wav"
    sf.write(str(audio), samples, SR)
    return AnswerMeta(
        answer_id="a_001",
        question_id="q_001",
        start_ts=0.0,
        end_ts=10.0,
        audio_path=str(audio),
        video_path="/media/a_001.mp4",
        voice=voice,
    )


class TestMeasurePitchEnergy:
    def test_detects_tone_frequency(self, tmp_path: Path):
        # A pure 200 Hz tone: pyin should land on ~200 Hz, voiced for the whole clip.
        result = voice.measure_pitch_energy(
            make_meta(tmp_path, samples=tone(200.0, 2.0)).audio_path
        )

        assert isinstance(result, PitchEnergyMetrics)
        assert result.pitch_mean_hz == pytest.approx(200.0, abs=5.0)
        assert result.pitch_std_hz is not None and result.pitch_std_hz < 5.0
        assert result.duration_seconds == pytest.approx(2.0, abs=0.01)
        assert 1.8 <= result.pitch_voiced_seconds <= 2.2
        # RMS of a 0.5-amplitude sine is 0.5/sqrt(2).
        assert result.energy_mean_rms == pytest.approx(0.5 / (2**0.5), rel=0.05)

    def test_silence_has_no_pitch_and_zero_energy(self, tmp_path: Path):
        result = voice.measure_pitch_energy(
            make_meta(tmp_path, samples=np.zeros(int(2.0 * SR))).audio_path
        )

        assert result.pitch_mean_hz is None
        assert result.pitch_std_hz is None
        assert result.pitch_voiced_seconds == 0.0
        assert result.energy_mean_rms == 0.0
        assert result.energy_std_rms == 0.0
        assert result.energy_half1_rms == 0.0
        assert result.energy_half2_rms == 0.0
        assert result.energy_half2_over_half1 is None

    def test_energy_half_dropoff_detected(self, tmp_path: Path):
        # Loud first half, quiet second half → half1 > half2, ratio ≈ 0.2/0.8.
        loud = tone(200.0, 1.0, amplitude=0.8)
        quiet = tone(200.0, 1.0, amplitude=0.2)
        result = voice.measure_pitch_energy(
            make_meta(tmp_path, samples=np.concatenate([loud, quiet])).audio_path
        )

        assert result.energy_half1_rms is not None
        assert result.energy_half2_rms is not None
        assert result.energy_half1_rms > result.energy_half2_rms
        assert result.energy_half2_over_half1 == pytest.approx(0.25, rel=0.15)
        assert result.pitch_mean_hz == pytest.approx(200.0, abs=5.0)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError, match="no audio segment"):
            voice.measure_pitch_energy("/nonexistent/a_001.wav")

    def test_empty_audio_files_to_zero_metrics(self, tmp_path: Path):
        path = tmp_path / "empty.wav"
        sf.write(str(path), np.zeros(0), SR)

        result = voice.measure_pitch_energy(path)

        assert result.duration_seconds == 0.0
        assert result.pitch_mean_hz is None
        assert result.energy_mean_rms == 0.0


class TestAnalyzePitchEnergy:
    def test_sets_voice_pitch_energy_on_frozen_copy(self, tmp_path: Path):
        meta = make_meta(tmp_path, samples=tone(200.0, 1.0))

        updated = voice.analyze_pitch_energy(meta)

        assert updated is not meta
        assert updated.voice is not None and updated.voice.pitch_energy is not None
        assert updated.voice.pitch_energy.pitch_mean_hz == pytest.approx(200.0, abs=5.0)
        assert meta.voice is None  # original untouched

    def test_works_without_transcript(self, tmp_path: Path):
        # Unlike pace/fillers/pauses, pitch/energy reads the waveform, not words.
        meta = make_meta(tmp_path, samples=tone(300.0, 1.0))
        assert meta.transcript is None

        updated = voice.analyze_pitch_energy(meta)

        assert updated.voice is not None and updated.voice.pitch_energy is not None

    def test_missing_file_raises(self, tmp_path: Path):
        meta = AnswerMeta(
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=10.0,
            audio_path=str(tmp_path / "gone.wav"),
            video_path="/media/a_001.mp4",
        )

        with pytest.raises(FileNotFoundError, match="no audio segment"):
            voice.analyze_pitch_energy(meta)

    def test_preserves_existing_voice_fields(self, tmp_path: Path):
        prior = VoiceMetrics(
            pace=PaceMetrics(wpm=90.0, word_count=3, speaking_seconds=2.0),
            fillers=FillerMetrics(count=1, rate_per_minute=30.0, speaking_seconds=2.0),
            pauses=PauseMetrics(count=1, total_seconds=0.5, longest_seconds=0.5),
        )
        meta = make_meta(tmp_path, samples=tone(200.0, 1.0), voice=prior)

        updated = voice.analyze_pitch_energy(meta)

        assert meta.voice == prior  # original untouched
        assert updated.voice is not None
        assert updated.voice.pace == prior.pace  # sibling fields preserved
        assert updated.voice.fillers == prior.fillers
        assert updated.voice.pauses == prior.pauses
        assert updated.voice.pitch_energy is not None

    def test_round_trips_through_to_dict(self, tmp_path: Path):
        updated = voice.analyze_pitch_energy(make_meta(tmp_path, samples=tone(200.0, 1.0)))

        restored = PitchEnergyMetrics.from_dict(updated.voice.pitch_energy.to_dict())  # type: ignore[union-attr]

        assert restored == updated.voice.pitch_energy  # type: ignore[union-attr]
        assert restored.pitch_mean_hz == updated.voice.pitch_energy.pitch_mean_hz  # type: ignore[union-attr]
