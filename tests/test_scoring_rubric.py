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


def write_rubric(tmp_path: Path, knobs: str, bands: str = "") -> Path:
    path = tmp_path / "rubric.md"
    path.write_text(
        knobs + "\n## Rolling up\n" + WEIGHTS_TABLE + bands, encoding="utf-8"
    )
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

    def test_loads_structure_bands_and_signals(self):
        r = load_rubric(RUBRIC)

        assert r.structure_bands == {
            1: "No structure; jumps around; never lands a conclusion",
            2: "Partial structure; missing Result or Action; needs prompting to organize",
            3: "Clear structure; follows a recognizable arc; reaches a conclusion",
            4: "Tight structure; frames the problem, reasons stepwise, states outcome and learning",
        }
        assert r.structure_signal is not None
        assert "STAR adherence" in r.structure_signal

    def test_loads_ownership_bands_and_signals(self):
        r = load_rubric(RUBRIC)

        assert r.ownership_bands == {
            1: 'All "we"; can\'t identify what the candidate did; no decisions owned',
            2: 'Mostly "we"; vague on personal contribution; describes tasks not decisions',
            3: "Clear personal ownership of specific decisions; some scope/impact stated",
            4: "Drove key decisions; articulates impact, trade-offs, and what they'd change",
        }
        assert r.ownership_signal is not None
        assert '"I" vs "we"' in r.ownership_signal

    def test_loads_technical_depth_bands_and_signals(self):
        r = load_rubric(RUBRIC)

        assert r.technical_depth_bands == {
            1: "Vague or incorrect; buzzwords without substance; no depth when probed",
            2: "Surface-level correct; stops at the obvious; little on trade-offs",
            3: "Correct and reasonably deep; explains *why*, not just *what*; some trade-offs",
            4: "Deep and precise; discusses alternatives, failure modes, and trade-offs unprompted",
        }
        assert r.technical_depth_signal is not None
        assert "specificity of technical claims" in r.technical_depth_signal

    def test_loads_communication_bands_and_signals(self):
        r = load_rubric(RUBRIC)

        assert r.communication_bands == {
            1: "WPM <90 or >190; >12 fillers/min; frequent silences >4s; rambling",
            2: "WPM 90–110 or 170–190; 6–12 fillers/min; occasional long silences",
            3: "WPM 110–170; 3–6 fillers/min; pauses purposeful, not stalling",
            4: "WPM 120–160; <3 fillers/min; crisp, well-paced, easy to follow",
        }
        assert r.communication_signal is not None
        assert "WPM, filler rate" in r.communication_signal

    def test_missing_band_section_is_empty_not_fatal(self, tmp_path: Path):
        path = write_rubric(tmp_path, "- `wpm_ideal = (120, 160)`\n")

        r = load_rubric(path)

        assert r.structure_bands == {}
        assert r.ownership_bands == {}
        assert r.technical_depth_bands == {}
        assert r.communication_bands == {}


# Story 41a: the weighted-score band list and the persona voice/rules. The
# boundary case is 1.75, which the rubric gives to "No hire" via a separate
# `1.75–2.49` row — `hi_closed` is what keeps a lookup from answering
# "Strong no hire" for it, so it is pinned here rather than trusted.
OVERALL_BAND_LIST = """- `< 1.75` → Strong no hire
- `1.75–2.49` → No hire
- `2.50–3.24` → Hire
- `≥ 3.25` → Strong hire
"""


def band_labels(r: Rubric) -> list[str]:
    return [b.label for b in r.overall_bands]


def band_named(r: Rubric, label: str):
    return next(b for b in r.overall_bands if b.label == label)


class TestOverallBands:
    def test_loads_every_band_from_the_real_rubric(self):
        assert band_labels(load_rubric(RUBRIC)) == [
            "Strong no hire",
            "No hire",
            "Hire",
            "Strong hire",
        ]

    def test_open_ended_low_band_is_unbounded_below_and_exclusive(self):
        band = band_named(load_rubric(RUBRIC), "Strong no hire")

        assert band.lo is None
        assert band.hi == 1.75
        assert band.hi_closed is False

    def test_open_ended_high_band_is_unbounded_above(self):
        band = band_named(load_rubric(RUBRIC), "Strong hire")

        assert band.lo == 3.25
        assert band.hi is None

    def test_range_band_keeps_both_bounds_closed(self):
        band = band_named(load_rubric(RUBRIC), "Hire")

        assert (band.lo, band.hi, band.hi_closed) == (2.5, 3.24, True)

    def test_en_dash_ranges_parse(self, tmp_path: Path):
        """The rubric separates ranges with an en-dash; a plain '-' split misses them."""
        path = write_rubric(tmp_path, "- `wpm_ideal = (120, 160)`\n", OVERALL_BAND_LIST)

        assert band_labels(load_rubric(path)) == [
            "Strong no hire",
            "No hire",
            "Hire",
            "Strong hire",
        ]

    def test_hyphen_ranges_also_parse(self, tmp_path: Path):
        path = write_rubric(
            tmp_path,
            "- `wpm_ideal = (120, 160)`\n",
            OVERALL_BAND_LIST.replace("–", "-"),
        )

        assert band_labels(load_rubric(path)) == [
            "Strong no hire",
            "No hire",
            "Hire",
            "Strong hire",
        ]

    def test_the_1_75_boundary_belongs_to_no_hire_not_strong_no_hire(self, tmp_path: Path):
        """A 1.75 score is in `1.75–2.49`, not `< 1.75`: hi_closed decides this."""
        path = write_rubric(tmp_path, "- `wpm_ideal = (120, 160)`\n", OVERALL_BAND_LIST)
        bands = load_rubric(path).overall_bands

        def first_match(score: float) -> str | None:
            for band in bands:
                low_ok = band.lo is None or score >= band.lo
                if band.hi is None:
                    high_ok = True
                else:
                    high_ok = score <= band.hi if band.hi_closed else score < band.hi
                if low_ok and high_ok:
                    return band.label
            return None

        assert first_match(1.75) == "No hire"
        assert first_match(1.74) == "Strong no hire"
        assert first_match(2.49) == "No hire"
        assert first_match(2.50) == "Hire"
        assert first_match(3.25) == "Strong hire"

    def test_missing_band_list_is_empty_not_fatal(self, tmp_path: Path):
        path = write_rubric(tmp_path, "- `wpm_ideal = (120, 160)`\n")

        r = load_rubric(path)

        assert r.overall_bands == []
        assert r.weights["presence"] == 0.15  # loader still produces a usable rubric


class TestPersonaVoice:
    def test_voice_paragraph_loads_from_the_real_rubric(self):
        voice = load_rubric(RUBRIC).persona_voice

        assert voice is not None
        assert voice.startswith("a senior engineer's debrief to a peer")
        assert "No praise inflation" in voice

    def test_voice_joins_a_wrapped_paragraph_into_one_line(self, tmp_path: Path):
        path = write_rubric(
            tmp_path,
            "- `wpm_ideal = (120, 160)`\n",
            "## Persona / review voice\n\n**Voice:** direct, specific,\nunhedged.\n",
        )

        assert load_rubric(path).persona_voice == "direct, specific, unhedged."

    def test_rules_load_from_the_real_rubric(self):
        rules = load_rubric(RUBRIC).persona_rules

        assert len(rules) == 6
        assert rules[0] == (
            "Never re-score, re-rank, or contradict a competency score you were given."
        )
        assert "not applicable" in rules[3]
        assert rules[3].endswith("do not fill the gap with speculation.")

    def test_rules_join_a_wrapped_bullet_into_one_rule(self, tmp_path: Path):
        """A rule wrapped over two source lines must stay ONE rule — a silently
        truncated rule would weaken a constraint the model is told it must obey."""
        path = write_rubric(
            tmp_path,
            "- `wpm_ideal = (120, 160)`\n",
            "## Persona / review voice\n\n**Rules:**\n"
            "- When a competency was not applicable or could not\n  be scored, say so plainly.\n",
        )

        expected = (
            "When a competency was not applicable or could not be scored, say so plainly."
        )
        assert load_rubric(path).persona_rules == [expected]

    def test_voice_label_is_not_parsed_as_a_rule(self, tmp_path: Path):
        path = write_rubric(
            tmp_path,
            "- `wpm_ideal = (120, 160)`\n",
            "## Persona / review voice\n\n**Voice:** blunt.\n\n**Rules:**\n- Be brief.\n",
        )

        r = load_rubric(path)

        assert r.persona_voice == "blunt."
        assert r.persona_rules == ["Be brief."]

    def test_missing_persona_section_is_empty_not_fatal(self, tmp_path: Path):
        r = load_rubric(write_rubric(tmp_path, "- `wpm_ideal = (120, 160)`\n"))

        assert r.persona_voice is None
        assert r.persona_rules == []
        assert r.weights["presence"] == 0.15
