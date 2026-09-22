"""Epic 3 / Story 13a: ffmpeg conversion seam tests.

Hermetic — ``normalize`` takes an injectable binary, so tests drive success and
failure with a fake shell script and never invoke a real ffmpeg. This module
only exercises the seam: the segmentation wiring that consumes
:class:`Conversion` lands with Story 13b.
"""

from pathlib import Path

import pytest

from mockmate.capture.convert import Conversion, ffmpeg_available, normalize


def make_fake_ffmpeg(tmp_path: Path, *, succeed: bool = True, create_outputs: bool = True) -> Path:
    """A stand-in ffmpeg that materializes any ``.wav``/``.mp4`` output paths."""
    exit_code = "0" if succeed else "1"
    pattern = "*.wav|*.mp4" if create_outputs else "*.zzz"
    script = tmp_path / "fake_ffmpeg"
    script.write_text(
        "#!/bin/sh\n"
        "for arg in \"$@\"; do\n"
        "  case \"$arg\" in\n"
        f"    {pattern}) : > \"$arg\" ;;\n"
        "  esac\n"
        "done\n"
        f"exit {exit_code}\n"
    )
    script.chmod(0o755)
    return script


class TestFfmpegAvailable:
    def test_returns_path_when_name_is_an_existing_file(self, tmp_path: Path):
        fake = make_fake_ffmpeg(tmp_path)
        assert ffmpeg_available(str(fake)) == str(fake)

    def test_returns_none_for_a_missing_name(self, tmp_path: Path):
        assert ffmpeg_available(str(tmp_path / "nope")) is None

    def test_returns_candidate_or_none_when_searching_path(self):
        assert ffmpeg_available() is None or "/" in ffmpeg_available()


class TestNormalize:
    def test_success_reports_converted_with_paths(self, tmp_path: Path):
        fake = make_fake_ffmpeg(tmp_path)
        raw = tmp_path / "clip.webm"
        raw.write_bytes(b"fake")
        audio, video = tmp_path / "out.wav", tmp_path / "out.mp4"

        result = normalize(raw, audio, video, ffmpeg_bin=str(fake))

        assert isinstance(result, Conversion)
        assert result.converted is True
        assert result.note is None
        assert Path(result.audio_path) == audio and audio.is_file()
        assert Path(result.video_path) == video and video.is_file()

    def test_nonzero_exit_reports_unconverted_with_note(self, tmp_path: Path):
        fake = make_fake_ffmpeg(tmp_path, succeed=False)
        raw = tmp_path / "clip.webm"
        raw.write_bytes(b"fake")

        result = normalize(raw, tmp_path / "out.wav", tmp_path / "out.mp4", ffmpeg_bin=str(fake))

        assert result.converted is False
        assert result.note is not None and "exit 1" in result.note

    def test_exit_zero_but_missing_output_reports_unconverted(self, tmp_path: Path):
        fake = make_fake_ffmpeg(tmp_path, create_outputs=False)
        raw = tmp_path / "clip.webm"
        raw.write_bytes(b"fake")

        result = normalize(raw, tmp_path / "out.wav", tmp_path / "out.mp4", ffmpeg_bin=str(fake))

        assert result.converted is False
        assert (tmp_path / "out.wav").exists() is False
        assert (tmp_path / "out.mp4").exists() is False

    def test_missing_binary_raises(self, tmp_path: Path):
        raw = tmp_path / "clip.webm"
        raw.write_bytes(b"fake")
        with pytest.raises(FileNotFoundError):
            normalize(raw, tmp_path / "out.wav", tmp_path / "out.mp4", ffmpeg_bin="/nope")
