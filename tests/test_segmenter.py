"""Epic 3 / Story 13: per-answer segmentation tests.

The segmentation seam is hermetic: ``segment_current_answer`` takes an
injectable ``ffmpeg_bin``, so tests drive success and failure with fake shell
scripts and never invoke a real ffmpeg. Every run lands either a normalized
``.wav``+``.mp4`` pair (``converted=True``) or a copied raw clip flagged
``converted=False`` — never a crash.
"""

import json
from pathlib import Path

import pytest

from mockmate.capture.recorder import begin_recording, end_recording
from mockmate.capture.segmenter import segment_current_answer
from mockmate.interview.questions import QuestionBank
from mockmate.interview.session import advance_answer, begin_answer, start_session
from mockmate.models import Session
from mockmate.storage import answer_media_paths, answer_raw_path


def question(i: int, role: str) -> dict:
    return {
        "id": f"q_{i:03d}",
        "role": role,
        "topic": "system_design",
        "difficulty": 3,
        "prompt": f"Prompt {i}",
        "reference_points": [],
        "depth_notes": "d",
    }


def make_session(tmp_path: Path, n: int = 3) -> Session:
    questions = [question(i, "senior_backend") for i in range(1, n + 1)]
    (tmp_path / "bank.json").write_text(json.dumps(questions))
    bank = QuestionBank.load_from_dir(tmp_path)
    return start_session("senior_backend", bank)


def make_fake_ffmpeg(tmp_path: Path, *, succeed: bool = True) -> Path:
    """A stand-in ffmpeg that materializes any ``.wav``/``.mp4`` output paths."""
    exit_code = "0" if succeed else "1"
    script = tmp_path / "fake_ffmpeg"
    script.write_text(
        "#!/bin/sh\n"
        "for arg in \"$@\"; do\n"
        "  case \"$arg\" in\n"
        "    *.wav|*.mp4) : > \"$arg\" ;;\n"
        "  esac\n"
        "done\n"
        f"exit {exit_code}\n"
    )
    script.chmod(0o755)
    return script


class Clock:
    def __init__(self, start: float = 0.0, step: float = 5.0) -> None:
        self.t = start
        self.step = step

    def __call__(self) -> float:
        value = self.t
        self.t += self.step
        return value


@pytest.fixture
def clock() -> Clock:
    return Clock()


def raw_clip_file(tmp_path: Path, name: str = "clip.webm") -> Path:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    src = raw / name
    src.write_bytes(b"fake webm bytes")
    return src


def record(session: Session, src: Path, clock: Clock) -> None:
    begin_recording(session, clock=clock)
    end_recording(session, str(src), clock=clock)


class TestNormalizedConversion:
    def test_segments_current_answer_to_wav_and_mp4(self, tmp_path, clock):
        session = make_session(tmp_path)
        begin_answer(session)
        src = raw_clip_file(tmp_path)
        record(session, src, clock)
        ffmpeg = make_fake_ffmpeg(tmp_path)

        meta = segment_current_answer(session, root=tmp_path, ffmpeg_bin=str(ffmpeg))

        assert meta is not None
        assert meta.converted is True
        assert meta.format_note is None
        assert meta.answer_id.startswith("a_")
        assert meta.question_id == "q_001"
        audio, video = answer_media_paths(session.session_id, meta.answer_id, root=tmp_path)
        assert Path(meta.audio_path) == audio and audio.is_file()
        assert Path(meta.video_path) == video and video.is_file()
        assert audio.suffix == ".wav" and video.suffix == ".mp4"

    def test_clip_moves_from_raw_clips_to_answers(self, tmp_path, clock):
        session = make_session(tmp_path)
        begin_answer(session)
        src = raw_clip_file(tmp_path)
        record(session, src, clock)
        ffmpeg = make_fake_ffmpeg(tmp_path)

        meta = segment_current_answer(session, root=tmp_path, ffmpeg_bin=str(ffmpeg))

        assert session.raw_clips == []
        assert session.answers == [meta]


class TestFallbackWhenNoFfmpeg:
    def test_keeps_raw_clip_and_flags_segment(self, tmp_path, clock):
        session = make_session(tmp_path)
        begin_answer(session)
        src = raw_clip_file(tmp_path)
        record(session, src, clock)

        meta = segment_current_answer(session, root=tmp_path, ffmpeg_bin="/nonexistent")

        assert meta is not None
        assert meta.converted is False
        assert meta.format_note is not None and "ffmpeg" in meta.format_note
        raw_path = answer_raw_path(
            session.session_id, meta.answer_id, suffix=".webm", root=tmp_path
        )
        assert raw_path.is_file()
        assert Path(meta.audio_path) == raw_path
        assert Path(meta.video_path) == raw_path
        assert session.answers == [meta] and session.raw_clips == []
        assert raw_path.read_bytes() == b"fake webm bytes"


class TestFallbackWhenConversionFails:
    def test_flags_segment_with_normalize_note(self, tmp_path, clock):
        session = make_session(tmp_path)
        begin_answer(session)
        src = raw_clip_file(tmp_path)
        record(session, src, clock)
        ffmpeg = make_fake_ffmpeg(tmp_path, succeed=False)

        meta = segment_current_answer(session, root=tmp_path, ffmpeg_bin=str(ffmpeg))

        assert meta.converted is False
        assert meta.format_note is not None and "ffmpeg failed" in meta.format_note
        assert Path(meta.audio_path).is_file()


class TestSegmentationFlows:
    def test_skip_is_a_noop_when_no_clip_is_anchored(self, tmp_path):
        session = make_session(tmp_path)
        begin_answer(session)
        assert segment_current_answer(session, root=tmp_path) is None
        assert session.answers == [] and session.raw_clips == []

    def test_each_answer_segments_at_its_boundary(self, tmp_path, clock):
        session = make_session(tmp_path)
        begin_answer(session)
        raw_a = raw_clip_file(tmp_path, "a.webm")
        record(session, raw_a, clock)
        metas = [segment_current_answer(session, root=tmp_path, ffmpeg_bin="/nonexistent")]
        advance_answer(session)
        raw_b = raw_clip_file(tmp_path, "b.webm")
        record(session, raw_b, clock)
        metas.append(segment_current_answer(session, root=tmp_path, ffmpeg_bin="/nonexistent"))

        assert [m.question_id for m in metas] == ["q_001", "q_002"]
        assert metas[0].answer_id != metas[1].answer_id
        assert Path(metas[0].video_path).name.endswith(".webm")
        assert Path(metas[1].video_path).name != metas[0].video_path
        assert session.answers == metas and session.raw_clips == []

    def test_missing_source_clip_raises(self, tmp_path, clock):
        session = make_session(tmp_path)
        begin_answer(session)
        begin_recording(session, clock=clock)
        end_recording(session, "/does/not/exist.webm", clock=clock)

        with pytest.raises(FileNotFoundError):
            segment_current_answer(session, root=tmp_path, ffmpeg_bin="/nonexistent")
