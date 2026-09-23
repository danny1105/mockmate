"""Epic 1 / Story 5: config-loading tests.

All tests inject a fake ``env`` mapping or a tmp ``.env`` — no real environment
values or a real ``.env`` file are relied upon.
"""

from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from mockmate.config import Settings, get_settings, load_settings


class TestDefaults:
    def test_empty_env_yields_env_example_defaults(self):
        s = load_settings(env={})
        assert s.whisper_model == "small"
        assert s.whisper_compute == "int8"
        assert s.video_sample_fps == 5
        assert s.body_landmarker_model == Path("models/holistic_landmarker.task")
        assert s.rubric_path == Path("docs/rubric.md")
        assert s.target_level == "senior_backend"
        assert s.ollama_host == "http://localhost:11434"
        assert s.ollama_model == "qwen2.5:7b"
        assert s.recordings_root == Path("data/recordings")
        assert s.questions_root == Path("data/questions")

    def test_settings_are_frozen(self):
        s = load_settings(env={})
        with pytest.raises(ValidationError):
            s.whisper_model = "medium"  # type: ignore[misc]


class TestEnvOverrides:
    @pytest.mark.parametrize(
        ("key", "value", "attr", "expected"),
        [
            ("WHISPER_MODEL", "medium", "whisper_model", "medium"),
            ("WHISPER_COMPUTE", "float16", "whisper_compute", "float16"),
            ("VIDEO_SAMPLE_FPS", "3", "video_sample_fps", 3),
            (
                "BODY_LANDMARKER_MODEL",
                "models/face.task",
                "body_landmarker_model",
                Path("models/face.task"),
            ),
            ("RUBRIC_PATH", "custom/rubric.md", "rubric_path", Path("custom/rubric.md")),
            ("TARGET_LEVEL", "staff", "target_level", "staff"),
            ("OLLAMA_HOST", "http://gpu:11434", "ollama_host", "http://gpu:11434"),
            ("OLLAMA_MODEL", "llama3:8b", "ollama_model", "llama3:8b"),
            ("RECORDINGS_ROOT", "/tmp/rec", "recordings_root", Path("/tmp/rec")),
            ("QUESTIONS_ROOT", "/tmp/questions", "questions_root", Path("/tmp/questions")),
        ],
    )
    def test_each_env_var_overrides_default(self, key, value, attr, expected):
        s = load_settings(env={key: value})
        assert getattr(s, attr) == expected

    def test_partial_env_keeps_other_defaults(self):
        s = load_settings(env={"WHISPER_MODEL": "base"})
        assert s.whisper_model == "base"
        assert s.video_sample_fps == 5


class TestValidation:
    @pytest.mark.parametrize("bad_fps", ["0", "-1", "not-a-number"])
    def test_rejects_invalid_video_sample_fps(self, bad_fps):
        with pytest.raises(ValidationError):
            load_settings(env={"VIDEO_SAMPLE_FPS": bad_fps})

    def test_rejects_unknown_env_shape_via_extra_forbid(self):
        with pytest.raises(ValidationError):
            Settings.model_validate({"not_a_setting": 1})


class TestDotenvFile:
    def test_reads_values_from_dotenv_file(self, tmp_path: Path):
        env_file = tmp_path / ".env"
        env_file.write_text(
            "# comment\n"
            "WHISPER_MODEL=base\n"
            "VIDEO_SAMPLE_FPS=4\n"
            'OLLAMA_HOST="http://localhost:11434"\n'
        )
        s = load_settings(env=dotenv_values(env_file))
        assert s.whisper_model == "base"
        assert s.video_sample_fps == 4


class TestGetSettings:
    def test_returns_cached_settings(self):
        get_settings.cache_clear()
        first = get_settings()
        second = get_settings()
        assert first is second
        get_settings.cache_clear()

    def test_returns_settings_instance(self):
        get_settings.cache_clear()
        assert isinstance(get_settings(), Settings)
        get_settings.cache_clear()
