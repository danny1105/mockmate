"""Epic 4 / Story 20a (Story 29 activation): load thresholds + weights from docs/rubric.md.

Single source of truth for scoring — nothing downstream hardcodes thresholds, and
changing the rubric must never require editing ``scoring/*.py``: tune the
``name = value`` knob lines and the weights table in ``docs/rubric.md``.

The loader reads two structures from the markdown; everything else is prose:
- knob lines: ``- `name = value` `` bullets under the "Default thresholds"
  sections. Values are numbers, ``(a, b)`` pairs, or non-numeric placeholders
  (e.g. ``TUNE`` → ``None``). An unknown knob name raises — a typo in the
  rubric fails loudly instead of being silently ignored.
- the competency-weights table under "Rolling up to an overall recommendation".

Note the weights table is the one structure read *unscoped*: ``_WEIGHT_RE``
matches any ``| name | 0.15 | … |`` row anywhere in the file, and only the
competency-name map filters it. So a table row added to any other section with
a numeric middle column is a candidate weight — keep non-weight tables out of
the rubric, or give their numeric columns no bare number. Sections whose
content must be read in isolation go through :func:`_section_text`.

:func:`load_rubric` is the pure reader (injectable path; unit-testable);
:func:`get_rubric` is the cached app accessor, mirroring ``get_settings``.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from mockmate.config import get_settings

_KNOB_RE = re.compile(r"^\s*-\s*`(\w+)\s*=\s*(.+?)`", re.MULTILINE)
_WEIGHT_RE = re.compile(
    r"^\|\s*([^|]+?)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*[^|]+\s*\|", re.MULTILINE
)

#: Rubric competency display names → output-contract keys. Structural mapping,
#: not a threshold — the numeric weights come from the file's table.
_COMPETENCY_KEYS: dict[str, str] = {
    "presence / confidence": "presence",
    "communication clarity": "communication",
    "technical depth": "technical_depth",
    "structure / problem-solving": "structure",
    "ownership / seniority": "ownership",
}


class OverallBand(BaseModel):
    """One row of the rubric's weighted-score → recommendation band list.

    ``lo``/``hi`` are the score bounds (``None`` = unbounded, e.g. the ``< 1.75``
    and ``≥ 3.25`` rows). ``hi_closed`` records whether the upper bound is
    inclusive, which the rubric's own wording decides: it gives ``< 1.75`` and
    ``1.75–2.49`` as separate rows, so a score of exactly 1.75 belongs to the
    *second* row. Without the flag a lookup would answer "Strong no hire" for
    1.75. ``lo_closed`` is always True (every lower bound is written ``X`` or
    ``≥ X``), so the lower side needs no flag.
    """

    model_config = ConfigDict(frozen=True)

    lo: float | None = None
    hi: float | None = None
    hi_closed: bool = True
    label: str


class Rubric(BaseModel):
    """Thresholds + weights loaded from docs/rubric.md.

    ``None`` means the knob is absent or a placeholder (e.g. ``fidget_variance_max
    = TUNE``); Story 20's scorers fail loudly if they need a knob that is missing.
    ``wpm_ideal`` is the score-4 band; the ``wpm_band*`` / ``filler_band*`` edges
    follow the rubric's prose bands. ``weights`` are Story 32's rollup weights
    (loaded now for completeness).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Presence — voice (Story 20) + body (Epic 5)
    eye_contact_target: float | None = None
    posture_angle_ok: float | None = None
    posture_upright_frac: float | None = None
    fidget_variance_max: float | None = None
    energy_dropoff_ratio: float | None = None

    # Communication
    wpm_ideal: tuple[float, float] | None = None
    wpm_band2_low: float | None = None
    wpm_band3_low: float | None = None
    wpm_band3_high: float | None = None
    wpm_band2_high: float | None = None
    filler_per_min_target: float | None = None
    filler_band4_max: float | None = None
    filler_band3_max: float | None = None
    filler_band2_max: float | None = None
    silence_flag_seconds: float | None = None

    # Rollup weights (Story 32)
    weights: dict[str, float] = Field(default_factory=dict)

    # Content-competency bands (Epic 7 / Stories 39–40): the LLM's grading
    # criteria, machine-read from the rubric's own 1–4 band tables. The LLM
    # prompts are built from these verbatim, so the rubric stays the source of
    # truth for WHAT makes a 1 vs a 4, not just for numeric thresholds. Empty
    # dict = section missing → the LLM grader degrades to "pending" rather than
    # inventing criteria.
    structure_signal: str | None = None
    structure_bands: dict[int, str] = Field(default_factory=dict)
    ownership_signal: str | None = None
    ownership_bands: dict[int, str] = Field(default_factory=dict)
    technical_depth_signal: str | None = None
    technical_depth_bands: dict[int, str] = Field(default_factory=dict)
    communication_signal: str | None = None
    communication_bands: dict[int, str] = Field(default_factory=dict)

    # Weighted-score → recommendation bands (Epic 7 / Story 41). Story 41b looks
    # a ``full_score`` up here to fill ``recommendation``; an incomplete score
    # never reaches the lookup, so a drifted/empty list degrades to the
    # "delivery-only" fallback rather than inventing a verdict.
    overall_bands: list[OverallBand] = Field(default_factory=list)

    # Persona review voice (Epic 7 / Story 41). ``persona_voice`` is the prose
    # "Voice:" paragraph; ``persona_rules`` the "Rules:" bullets. 41c's prompt is
    # built from these verbatim, so what the reviewer is *forbidden* to do lives
    # in the rubric next to the thresholds, not in a Python string literal.
    persona_voice: str | None = None
    persona_rules: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> Rubric:
        return cls.model_validate(data)


_KNOB_FIELDS = frozenset(Rubric.model_fields) - {
    "weights",
    "structure_signal",
    "structure_bands",
    "ownership_signal",
    "ownership_bands",
    "technical_depth_signal",
    "technical_depth_bands",
    "communication_signal",
    "communication_bands",
    "overall_bands",
    "persona_voice",
    "persona_rules",
}


def load_rubric(path: str | Path | None = None) -> Rubric:
    """Read thresholds + weights from the rubric markdown at ``path`` (defaults
    to ``Settings.rubric_path``).

    Raises :class:`FileNotFoundError` when the file is absent and
    :class:`ValueError` when a knob name maps to nothing or a weight row is
    missing — a corrupted or drifted rubric must fail loudly, never re-score.
    """

    path = Path(path) if path is not None else get_settings().rubric_path
    if not path.is_file():
        raise FileNotFoundError(f"rubric not found: {path}")
    text = path.read_text(encoding="utf-8")

    knobs = _parse_knobs(text)
    unknown = set(knobs) - _KNOB_FIELDS
    if unknown:
        raise ValueError(f"unknown rubric knob(s): {', '.join(sorted(unknown))}")

    weights = _parse_weights(text)
    missing = set(_COMPETENCY_KEYS.values()) - set(weights)
    if missing:
        raise ValueError(f"rubric missing weight row(s): {', '.join(sorted(missing))}")

    structure_signal, structure_bands = _section_bands(text, "Structure / Problem-Solving")
    ownership_signal, ownership_bands = _section_bands(text, "Ownership / Seniority")
    depth_signal, depth_bands = _section_bands(text, "Technical Depth")
    communication_signal, communication_bands = _section_bands(text, "Communication Clarity")
    persona_voice, persona_rules = _section_persona(text)
    return Rubric(
        **{**knobs, "weights": weights},
        structure_signal=structure_signal,
        structure_bands=structure_bands,
        ownership_signal=ownership_signal,
        ownership_bands=ownership_bands,
        technical_depth_signal=depth_signal,
        technical_depth_bands=depth_bands,
        communication_signal=communication_signal,
        communication_bands=communication_bands,
        overall_bands=_parse_overall_bands(text),
        persona_voice=persona_voice,
        persona_rules=persona_rules,
    )


_SIGNALS_RE = re.compile(r"Signals:\**\s+(.+)")
_BAND_ROW_RE = re.compile(r"^\|\s*([1-4])\s*\|\s*(.+?)\s*\|$", re.MULTILINE)


def _section_text(text: str, heading: str) -> str | None:
    """Body of the ``## `` section whose title contains ``heading``.

    Scans from the heading line up to the next ``## `` heading, so a section's
    parsers never read a sibling's rows. The terminator regex requires a space
    after exactly two ``#``, so ``### `` subsections stay inside the section's
    body rather than cutting it short. Missing section → ``None``.
    """
    match = re.search(rf"^## .*{re.escape(heading)}.*$", text, re.MULTILINE)
    if match is None:
        return None
    start = match.end()
    nxt = re.search(r"^## ", text[start:], re.MULTILINE)
    return text[start:] if nxt is None else text[start : start + nxt.start()]


def _section_bands(text: str, heading: str) -> tuple[str | None, dict[int, str]]:
    """Machine-read one content-competency section: Signals line + 1–4 band rows.

    Missing section → ``(None, {})``; a drifted section never blocks the loader
    (the free heuristic path does not need the bands).
    """
    section = _section_text(text, heading)
    if section is None:
        return None, {}
    signal_match = _SIGNALS_RE.search(section)
    signal = signal_match.group(1).strip() if signal_match else None
    bands = {int(score): row.strip() for score, row in _BAND_ROW_RE.findall(section)}
    return signal, bands


#: A band row, e.g. ``- `< 1.75` → Strong no hire`` / ``- `1.75–2.49` → No hire``.
#: The range separator is an en-dash (U+2013) in the rubric; both dashes are
#: accepted so a hand-edited hyphen still parses.
_BAND_RANGE_RE = re.compile(
    r"^\s*-\s*`\s*(?:(<|≥)\s*)?([0-9]+(?:\.[0-9]+)?)"
    r"(?:\s*[–—-]\s*([0-9]+(?:\.[0-9]+)?))?\s*`\s*→\s*(.+?)\s*$",
    re.MULTILINE,
)


def _parse_overall_bands(text: str) -> list[OverallBand]:
    """The weighted-score → recommendation band rows under "Rolling up".

    Handles the three shapes the rubric uses: ``< X`` (unbounded below, upper
    bound exclusive), ``X–Y`` (both closed), and ``≥ X`` (unbounded above).
    Missing list → ``[]``; the caller then leaves ``recommendation`` at the
    delivery-only fallback instead of guessing a verdict.
    """
    section = _section_text(text, "Rolling up")
    if section is None:
        return []
    bands: list[OverallBand] = []
    for prefix, start, end, label in _BAND_RANGE_RE.findall(section):
        start_value = float(start)
        if prefix == "<":
            bands.append(OverallBand(hi=start_value, hi_closed=False, label=label))
        elif prefix == "≥":
            bands.append(OverallBand(lo=start_value, label=label))
        else:
            bands.append(
                OverallBand(lo=start_value, hi=float(end), hi_closed=True, label=label)
            )
    return bands


_VOICE_LABEL = "**Voice:**"
_BULLET_RE = re.compile(r"^-\s+(.+)$")
#: A line that cannot continue a wrapped paragraph: blank, heading, table row,
#: bold-labelled block, or a new bullet.
_STRUCTURAL_RE = re.compile(r"^(\s*$|#{1,6}\s|\*\*|-\s|\|)")


def _section_persona(text: str) -> tuple[str | None, list[str]]:
    """Read the persona section's "Voice:" paragraph and its "Rules:" bullets.

    The bullets are the faithfulness constraints 41c hands the model verbatim,
    so they are parsed as data rather than duplicated in a prompt string.

    Both are read line-wise with continuation joining, because the rubric is
    hand-wrapped prose: a rule written across two source lines must still load
    as one rule. A dropped rule would be a *silently weakened* faithfulness
    constraint, so unlike the band list (whose rows are short, single-line, and
    fail safe by emptying the lookup) this parser must survive re-wrapping.

    Missing section → ``(None, [])``.
    """
    section = _section_text(text, "Persona / review voice")
    if section is None:
        return None, []

    voice: list[str] = []
    rules: list[list[str]] = []
    current: list[str] | None = None
    for line in section.splitlines():
        if line.startswith(_VOICE_LABEL):
            current = voice
            leading = line[len(_VOICE_LABEL) :].strip()
            if leading:
                voice.append(leading)
            continue
        bullet = _BULLET_RE.match(line)
        if bullet:
            current = [bullet.group(1).strip()]
            rules.append(current)
            continue
        if _STRUCTURAL_RE.match(line):
            current = None
            continue
        if current is not None:
            current.append(line.strip())

    return (" ".join(voice) or None), [" ".join(parts) for parts in rules]


def _parse_knobs(text: str) -> dict[str, object]:
    """All ``name = value`` knob bullets → parsed values (number / pair / None)."""
    return {name: _parse_value(raw) for name, raw in _KNOB_RE.findall(text)}


def _parse_value(raw: str) -> object:
    """Parse ``(a, b)`` as a float pair, a number as int/float, else None."""
    raw = raw.strip()
    pair = re.fullmatch(r"\(\s*([^,]+?)\s*,\s*([^,]+?)\s*\)", raw)
    if pair:
        return (float(pair.group(1)), float(pair.group(2)))
    try:
        return float(raw) if "." in raw else int(raw)
    except ValueError:
        return None


def _parse_weights(text: str) -> dict[str, float]:
    """Rows of the rollup table mapped to output-contract competency keys."""
    weights: dict[str, float] = {}
    for display, weight_raw in _WEIGHT_RE.findall(text):
        key = _COMPETENCY_KEYS.get(_normalize(display))
        if key is not None:
            weights[key] = float(weight_raw)
    return weights


def _normalize(name: str) -> str:
    """Lowercase and collapse whitespace for table-name matching."""
    return " ".join(name.lower().split())


@lru_cache(maxsize=1)
def get_rubric() -> Rubric:
    """Process-wide rubric from the configured ``Settings.rubric_path``."""
    return load_rubric()
