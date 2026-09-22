"""Epic 2 / Story 6: question bank loader tests.

Real-bank assertions run against the committed ``data/questions/`` sample;
failure-path assertions build banks in ``tmp_path`` so no real data is touched.
"""

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from mockmate.interview.questions import QuestionBank


def write_bank(root: Path, files: dict[str, object]) -> None:
    """Write ``{filename: json-serializable}`` under ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (root / name).write_text(json.dumps(payload))


class TestLoadFromDir:
    def test_loads_committed_sample_bank(self):
        bank = QuestionBank.load_from_dir(Path("data/questions"))
        assert len(bank) == 2
        assert bank.questions[0].id == "q_001"
        assert bank.roles() == ["senior_backend"]

    def test_loads_from_tmp_root(self, tmp_path: Path):
        write_bank(
            tmp_path,
            {
                "a.json": [
                    {
                        "id": "q_101",
                        "role": "backend",
                        "topic": "ds",
                        "difficulty": 3,
                        "prompt": "P",
                        "reference_points": ["rp"],
                        "depth_notes": "d",
                    }
                ]
            },
        )
        bank = QuestionBank.load_from_dir(tmp_path)
        assert len(bank) == 1
        assert bank.questions[0].id == "q_101"

    def test_files_processed_in_sorted_order(self, tmp_path: Path):
        question = lambda i: {  # noqa: E731
            "id": f"q_{i:03d}",
            "role": "backend",
            "topic": "ds",
            "difficulty": 3,
            "prompt": "P",
            "reference_points": [],
            "depth_notes": "d",
        }
        write_bank(tmp_path, {"b.json": [question(2)], "a.json": [question(1)]})
        bank = QuestionBank.load_from_dir(tmp_path)
        assert [q.id for q in bank] == ["q_001", "q_002"]

    def test_empty_dir_raises(self, tmp_path: Path):
        with pytest.raises(ValueError, match="no question files found"):
            QuestionBank.load_from_dir(tmp_path)

    def test_dir_without_json_is_empty_bank_error(self, tmp_path: Path):
        (tmp_path / "readme.txt").write_text("nope")
        with pytest.raises(ValueError, match="no question files found"):
            QuestionBank.load_from_dir(tmp_path)

    def test_malformed_json_raises(self, tmp_path: Path):
        (tmp_path / "bad.json").write_text("{ not json")
        with pytest.raises(ValueError, match="invalid JSON"):
            QuestionBank.load_from_dir(tmp_path)

    def test_non_array_file_raises(self, tmp_path: Path):
        write_bank(tmp_path, {"bad.json": {"id": "q_x"}})
        with pytest.raises(ValueError, match="JSON array"):
            QuestionBank.load_from_dir(tmp_path)

    def test_invalid_question_raises_with_file_context(self, tmp_path: Path):
        write_bank(tmp_path, {"bad.json": [{"id": "q_x", "prompt": "no schema"}]})
        with pytest.raises(ValueError, match="invalid question in .*bad.json"):
            QuestionBank.load_from_dir(tmp_path)

    def test_duplicate_id_across_files_raises(self, tmp_path: Path):
        question = {
            "id": "q_001",
            "role": "backend",
            "topic": "ds",
            "difficulty": 3,
            "prompt": "P",
            "reference_points": [],
            "depth_notes": "d",
        }
        write_bank(tmp_path, {"a.json": [question], "b.json": [question]})
        with pytest.raises(ValueError, match="duplicate question id 'q_001'"):
            QuestionBank.load_from_dir(tmp_path)


class TestConfigDrivenRoot:
    def test_default_root_follows_questions_root_env(self, tmp_path: Path, monkeypatch):
        write_bank(
            tmp_path,
            {"q.json": [
                {
                    "id": "q_001",
                    "role": "backend",
                    "topic": "ds",
                    "difficulty": 3,
                    "prompt": "P",
                    "reference_points": [],
                    "depth_notes": "d",
                }
            ]},
        )
        monkeypatch.setenv("QUESTIONS_ROOT", str(tmp_path))
        from mockmate.config import get_settings

        get_settings.cache_clear()
        try:
            bank = QuestionBank.load_from_dir()
            assert len(bank) == 1
        finally:
            get_settings.cache_clear()


class TestLookup:
    @pytest.fixture
    def bank(self, tmp_path: Path) -> QuestionBank:
        write_bank(
            tmp_path,
            {
                "questions.json": [
                    {
                        "id": "q_001",
                        "role": "senior_backend",
                        "topic": "system_design",
                        "difficulty": 3,
                        "prompt": "Design a rate limiter.",
                        "reference_points": ["distributed state"],
                        "depth_notes": "senior covers distributed state",
                    },
                    {
                        "id": "q_002",
                        "role": "senior_backend",
                        "topic": "behavioral",
                        "difficulty": 2,
                        "prompt": "A disagreement.",
                        "reference_points": [],
                        "depth_notes": "star + ownership",
                    },
                    {
                        "id": "q_003",
                        "role": "frontend",
                        "topic": "system_design",
                        "difficulty": 3,
                        "prompt": "Design a search box.",
                        "reference_points": ["debounce"],
                        "depth_notes": "senior covers trade-offs",
                    },
                ]
            },
        )
        return QuestionBank.load_from_dir(tmp_path)

    def test_roles_sorted_and_unique(self, bank):
        assert bank.roles() == ["frontend", "senior_backend"]

    def test_questions_for_role_filters_and_keeps_bank_order(self, bank):
        backend = bank.questions_for_role("senior_backend")
        assert [q.id for q in backend] == ["q_001", "q_002"]

    def test_questions_for_role_unknown_role_empty(self, bank):
        assert bank.questions_for_role("ml") == []

    def test_behavioral_question_allows_empty_reference_points(self, bank):
        q = bank.get("q_002")
        assert q.reference_points == []
        assert q.depth_notes

    def test_get_returns_question(self, bank):
        assert bank.get("q_001").prompt == "Design a rate limiter."

    def test_get_unknown_raises_key_error(self, bank):
        with pytest.raises(KeyError):
            bank.get("q_missing")

    def test_bank_is_frozen(self, bank):
        with pytest.raises(FrozenInstanceError):
            bank.questions = ()  # type: ignore[misc]
