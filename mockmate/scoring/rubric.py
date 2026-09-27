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
    return Rubric(
        **{**knobs, "weights": weights},
        structure_signal=structure_signal,
        structure_bands=structure_bands,
        ownership_signal=ownership_signal,
        ownership_bands=ownership_bands,
        technical_depth_signal=depth_signal,
        technical_depth_bands=depth_bands,
    )


_SIGNALS_RE = re.compile(r"Signals:\**\s+(.+)")
_BAND_ROW_RE = re.compile(r"^\|\s*([1-4])\s*\|\s*(.+?)\s*\|$", re.MULTILINE)


def _section_bands(text: str, heading: str) -> tuple[str | None, dict[int, str]]:
    """Machine-read one content-competency section: Signals line + 1–4 band rows.

    Scans from the ``## `` section whose title contains ``heading`` up to the
    next section, then extracts the ``Signals:`` line and its ``| 1 | … |``
    band table. Missing section → ``(None, {})``; a drifted section never blocks
    the loader (the free heuristic path does not need the bands).
    """
    match = re.search(rf"^## .*{re.escape(heading)}.*$", text, re.MULTILINE)
    if match is None:
        return None, {}
    start = match.end()
    nxt = re.search(r"^## ", text[start:], re.MULTILINE)
    section = text[start:] if nxt is None else text[start : start + nxt.start()]
    signal_match = _SIGNALS_RE.search(section)
    signal = signal_match.group(1).strip() if signal_match else None
    bands = {int(score): row.strip() for score, row in _BAND_ROW_RE.findall(section)}
    return signal, bands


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
