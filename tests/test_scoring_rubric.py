"""Epic 4 / Story 20a: rubric-loader tests — pure markdown-text → Rubric parsing.

Focused on the two contract-free guarantees of the loader: it reads every knob
and weight the scorer needs from docs/rubric.md (nothing hardcoded, nothing
silently dropped), and it fails loudly on a typo'd knob or missing weight row.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mockmate.scoring.rubric import Rubric, load_rubric

RUBRIC = Path("docs/rubric.md")

WEIGHTS_TABLE = """| Competency | Default weight | Source |
|---|---|---|
| Presence / Confidence | 0.15 | perception |
| Communication Clarity | 0.20 | perception |
| Technical Depth | 0.30 | content (LLM) |
| Structure / Problem-Solving | 0.20 | content (LLM) |
| Ownership / Seniority | 0.15 | content (LLM) |
"""


def write_rubric(tmp_path: Path, knobs: str) -> Path:
    path = tmp_path / "rubric.md"
    path.write_text(knobs + "\n## Rolling up\n" + WEIGHTS_TABLE, encoding="utf-8")
    return path


class TestLoadRubric:
    def test_loads_communication_thresholds(self):
        r = load_rubric(RUBRIC)

        assert r.wpm_ideal == (120.0, 160.0)
        assert r.wpm_band2_low == 90.0
        assert r.wpm_band3_low == 110.0
        assert r.wpm_band3_high == 170.0
        assert r.wpm_band2_high == 190.0
        assert r.filler_per_min_target == 5.0
        assert r.filler_band4_max == 3.0
        assert r.filler_band3_max == 6.0
        assert r.filler_band2_max == 12.0
        assert r.silence_flag_seconds == 3.0

    def test_loads_presence_thresholds(self):
        r = load_rubric(RUBRIC)

        assert r.eye_contact_target == 0.6
        assert r.posture_angle_ok == 15.0
        assert r.posture_upright_frac == 0.7
        assert r.energy_dropoff_ratio == 0.7
        assert r.fidget_variance_max is None  # TUNE placeholder → not a number

    def test_loads_rollup_weights(self):
        r = load_rubric(RUBRIC)

        assert r.weights == {
            "presence": 0.15,
            "communication": 0.20,
            "technical_depth": 0.30,
            "structure": 0.20,
            "ownership": 0.15,
        }

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError, match="rubric not found"):
            load_rubric("/nonexistent/rubric.md")

    def test_unknown_knob_is_rejected(self, tmp_path: Path):
        path = write_rubric(tmp_path, "- `wpm_ideal = (120, 160)`\n- `typo_knob = 5`\n")

        with pytest.raises(ValueError, match="typo_knob"):
            load_rubric(path)

    def test_missing_weight_row_is_rejected(self, tmp_path: Path):
        partial = WEIGHTS_TABLE.replace("| Ownership / Seniority | 0.15 | content (LLM) |", "")
        path = tmp_path / "rubric.md"
        path.write_text("- `wpm_ideal = (120, 160)`\n\n## Rolling up\n" + partial, encoding="utf-8")

        with pytest.raises(ValueError, match="ownership"):
            load_rubric(path)

    def test_number_and_tuple_values(self, tmp_path: Path):
        path = write_rubric(
            tmp_path,
            "- `wpm_ideal = (110, 170)`\n"
            "- `silence_flag_seconds = 3.5`\n"
            "- `fidget_variance_max = TUNE`\n",
        )

        r = load_rubric(path)

        assert r.wpm_ideal == (110.0, 170.0)
        assert r.silence_flag_seconds == 3.5
        assert r.fidget_variance_max is None
        assert r.wpm_band2_low is None  # absent knob stays None, not invented
        assert r.weights["presence"] == 0.15

    def test_round_trips_through_dict(self):
        r = load_rubric(RUBRIC)

        assert Rubric.from_dict(r.to_dict()) == r
