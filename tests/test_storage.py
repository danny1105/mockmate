"""Epic 1 / Story 4: storage-layout tests.

Everything runs against ``tmp_path`` via the injectable ``root`` — no real
``data/recordings/`` is touched.
"""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from mockmate.models import AnswerMeta, Session
from mockmate.storage import (
    AUDIO_SUFFIX,
    VIDEO_SUFFIX,
    answer_media_paths,
    answer_meta,
    create_session_dir,
    session_dir,
)


def make_session(session_id: str = "s_001") -> Session:
    return Session(
        session_id=session_id,
        role="senior_backend",
        question_ids=["q_001"],
        started_at=datetime(2026, 9, 22, 10, 0, tzinfo=timezone.utc),
    )


class TestSessionDir:
    def test_resolves_under_root(self, tmp_path: Path):
        assert session_dir("s_001", root=tmp_path) == tmp_path / "s_001"

    def test_create_makes_directory(self, tmp_path: Path):
        path = create_session_dir("s_001", root=tmp_path)
        assert path.is_dir()

    def test_create_is_idempotent(self, tmp_path: Path):
        first = create_session_dir("s_001", root=tmp_path)
        second = create_session_dir("s_001", root=tmp_path)
        assert first == second and second.is_dir()

    @pytest.mark.parametrize("bad_id", ["", ".", "..", "../evil", "a/b", "/abs"])
    def test_rejects_unsafe_ids(self, tmp_path: Path, bad_id: str):
        with pytest.raises(ValueError, match="path component"):
            session_dir(bad_id, root=tmp_path)


class TestConfigDrivenRoot:
    def test_default_root_follows_recordings_root_env(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("RECORDINGS_ROOT", str(tmp_path / "from_config"))
        from mockmate.config import get_settings

        get_settings.cache_clear()
        try:
            path = create_session_dir("s_001")
            assert path == tmp_path / "from_config" / "s_001"
            assert path.is_dir()
        finally:
            get_settings.cache_clear()


class TestAnswerMediaPaths:
    def test_returns_wav_and_mp4_under_session_dir(self, tmp_path: Path):
        audio, video = answer_media_paths("s_001", "a_001", root=tmp_path)
        assert audio == tmp_path / "s_001" / f"a_001{AUDIO_SUFFIX}"
        assert video == tmp_path / "s_001" / f"a_001{VIDEO_SUFFIX}"

    @pytest.mark.parametrize("bad_id", ["", "..", "../evil", "a/b"])
    def test_rejects_unsafe_answer_ids(self, tmp_path: Path, bad_id: str):
        with pytest.raises(ValueError, match="path component"):
            answer_media_paths("s_001", bad_id, root=tmp_path)


class TestAnswerMetaHelper:
    def test_returns_frozen_answer_meta_with_session_paths(self, tmp_path: Path):
        session = make_session()
        meta = answer_meta(
            session,
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=120.5,
            root=tmp_path,
        )
        assert isinstance(meta, AnswerMeta)
        audio, video = answer_media_paths(
            session.session_id, "a_001", root=tmp_path
        )
        assert meta.audio_path == str(audio)
        assert meta.video_path == str(video)
        with pytest.raises(Exception):
            meta.answer_id = "changed"  # frozen model

    def test_creates_session_dir(self, tmp_path: Path):
        session = make_session()
        answer_meta(
            session,
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=1.0,
            root=tmp_path,
        )
        assert (tmp_path / "s_001").is_dir()

    def test_does_not_mutate_session(self, tmp_path: Path):
        session = make_session()
        answer_meta(
            session,
            answer_id="a_001",
            question_id="q_001",
            start_ts=0.0,
            end_ts=1.0,
            root=tmp_path,
        )
        assert session.answers == []

    def test_rejects_end_before_start(self, tmp_path: Path):
        session = make_session()
        with pytest.raises(Exception):
            answer_meta(
                session,
                answer_id="a_001",
                question_id="q_001",
                start_ts=10.0,
                end_ts=5.0,
                root=tmp_path,
            )
