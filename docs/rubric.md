# Interview Scoring Rubric

**Target level:** Senior Backend Engineer (change `TARGET_LEVEL` in one place; every band is written relative to this bar)

This rubric is the single source of truth for scoring. The heuristic engine, the trained
classifier, and the LLM persona review all read from it. Do not hardcode thresholds elsewhere —
reference this file.

---

## How it works

```
raw signals  ──►  competency score (1–4)  ──►  persona-voiced review
(perception)      (this rubric maps them)      (templated v1, LLM v2)
```

- **Perception signals** = the free, no-LLM outputs (MediaPipe, Whisper, librosa).
- **Content signals** = derived from the transcript. Heuristics do a weak job here; the LLM
  (Epic 7) does the real work. Marked **[content]** below.
- Every competency produces: a **score 1–4** and the **evidence** that justified it.

## The 1–4 scale (hiring-committee style)

| Score | Label | Meaning |
|---|---|---|
| 1 | Strong no | Below bar; would block the hire on this dimension |
| 2 | No / mixed | Some signal but not at the target level |
| 3 | Yes | Meets the bar for the target level |
| 4 | Strong yes | Clearly above bar; a highlight of the interview |

---

## Competency 1 — Presence / Confidence
*Fed by perception signals only. Free to compute.*

**Signals:** eye-contact %, posture angle, fidget/gesture variance, vocal energy (RMS), pause length.

| Score | What it looks like |
|---|---|
| 1 | Eye contact <30%; slumped/collapsing posture; high fidget; flat, low energy throughout |
| 2 | Eye contact 30–55%; inconsistent posture; noticeable fidgeting or energy drop in 2nd half |
| 3 | Eye contact 55–75%; upright, stable posture; energy steady; minor nerves only |
| 4 | Eye contact >75%; open, composed posture; controlled gestures; consistent energy |

**Default thresholds (machine-read by `scoring/rubric.py` — tune here, never in code):**
- `eye_contact_target = 0.60`
- `posture_angle_ok = 15`  (degrees each side of upright)
- `posture_upright_frac = 0.7`  (share of frames inside `posture_angle_ok` counting as "upright, stable posture")
- `fidget_variance_max = TUNE` (calibrate on baseline clips)
- `energy_dropoff_ratio = 0.7`  (flag if 2nd-half RMS < 0.7 × 1st-half RMS)

---

## Competency 2 — Communication Clarity
*Fed by perception signals (delivery). Free to compute.*

**Signals:** WPM, filler rate, long silences, run-on vs. structured pacing.

| Score | What it looks like |
|---|---|
| 1 | WPM <90 or >190; >12 fillers/min; frequent silences >4s; rambling |
| 2 | WPM 90–110 or 170–190; 6–12 fillers/min; occasional long silences |
| 3 | WPM 110–170; 3–6 fillers/min; pauses purposeful, not stalling |
| 4 | WPM 120–160; <3 fillers/min; crisp, well-paced, easy to follow |

**Default thresholds (machine-read by `scoring/rubric.py` — tune here, never in code):**
- `wpm_ideal = (120, 160)`  (score-4 band; 1 if <90 or >190, 2 if 90–110 or 170–190, 3 if 110–170)
- `wpm_band2_low = 90`
- `wpm_band3_low = 110`
- `wpm_band3_high = 170`
- `wpm_band2_high = 190`
- `filler_per_min_target = 5`  (below = good; cited in evidence)
- `filler_band4_max = 3.0`  (fillers/min: 4 if <3, 3 if 3–6, 2 if 6–12, 1 if ≥12)
- `filler_band3_max = 6.0`
- `filler_band2_max = 12.0`
- `silence_flag_seconds = 3.0`

---

## Competency 3 — Technical Depth  **[content]**
*Transcript only. Heuristics are weak here — this is the LLM's primary job in Epic 7.*

**Signals:** specificity of technical claims, correctness, depth of reasoning, awareness of trade-offs.

| Score | What it looks like |
|---|---|
| 1 | Vague or incorrect; buzzwords without substance; no depth when probed |
| 2 | Surface-level correct; stops at the obvious; little on trade-offs |
| 3 | Correct and reasonably deep; explains *why*, not just *what*; some trade-offs |
| 4 | Deep and precise; discusses alternatives, failure modes, and trade-offs unprompted |

**v1 heuristic proxy (rough, flag-only):** count of concrete technical nouns / named tools /
numbers vs. total words. Low ratio → flag "may lack specifics." Do **not** treat this as a real score.

---

## Competency 4 — Structure / Problem-Solving  **[content]**
*Transcript only. LLM in Epic 7.*

**Signals:** STAR adherence (Situation, Task, Action, Result), logical ordering, does the answer
actually reach a conclusion.

| Score | What it looks like |
|---|---|
| 1 | No structure; jumps around; never lands a conclusion |
| 2 | Partial structure; missing Result or Action; needs prompting to organize |
| 3 | Clear structure; follows a recognizable arc; reaches a conclusion |
| 4 | Tight structure; frames the problem, reasons stepwise, states outcome and learning |

**v1 heuristic proxy:** detect presence of situation/action/result cue phrases. Flag missing
components. Again a flag, not a score.

---

## Competency 5 — Ownership / Seniority Signals  **[content]**
*Transcript only. LLM in Epic 7.*

**Signals:** "I" vs "we" ratio, concrete decisions the candidate personally drove, scope/impact,
discussion of trade-offs and consequences.

| Score | What it looks like |
|---|---|
| 1 | All "we"; can't identify what the candidate did; no decisions owned |
| 2 | Mostly "we"; vague on personal contribution; describes tasks not decisions |
| 3 | Clear personal ownership of specific decisions; some scope/impact stated |
| 4 | Drove key decisions; articulates impact, trade-offs, and what they'd change |

**v1 heuristic proxy:** first-person-singular vs. first-person-plural ratio on the transcript.
Very low ratio → flag "stayed at the team level."

---

## Rolling up to an overall recommendation

Weighted average, then map to a recommendation. Weights are tunable per role.

| Competency | Default weight | Source |
|---|---|---|
| Presence / Confidence | 0.15 | perception |
| Communication Clarity | 0.20 | perception |
| Technical Depth | 0.30 | content (LLM) |
| Structure / Problem-Solving | 0.20 | content (LLM) |
| Ownership / Seniority | 0.15 | content (LLM) |

**Overall band (weighted score):**
- `< 1.75` → Strong no hire
- `1.75–2.49` → No hire
- `2.50–3.24` → Hire
- `≥ 3.25` → Strong hire

> Note: with the free/no-LLM path, only Presence and Communication are truly scored (0.35 of the
> weight). The content competencies stay as *flags* until the LLM layer lands in Epic 7. Report an
> honest "delivery-only score" in v1 rather than faking the content scores.

---

## Output contract (what the scoring engine must emit per answer)

```json
{
  "competencies": {
    "presence":      { "score": 2, "evidence": ["eye contact 41% (<60% target)", "3 pauses >4s", "energy dropped 2nd half"], "status": "scored" },
    "communication": { "score": 3, "evidence": ["WPM 138", "4.1 fillers/min"], "status": "scored" },
    "technical_depth":  { "score": null, "flags": ["low specific-term ratio"], "note": "LLM required", "status": "pending" },
    "structure":        { "score": null, "flags": ["no clear Result"], "note": "LLM required", "status": "pending" },
    "ownership":        { "score": null, "flags": ["we/I ratio high"], "note": "LLM required", "status": "pending" }
  },
  "overall": { "delivery_score": 2.6, "full_score": null, "full_coverage": null, "recommendation": "delivery-only" },
  "narrative": null
}
```

**Competency `status`** distinguishes a *pending* competency from a *not applicable* one, because
both store `score: null` and mean opposite things. `pending` is an open question a re-run may still
answer; `not_applicable` is settled — e.g. Technical Depth on a behavioral question with no
`reference_points`, where a number would be fabricated and a re-run must not retry.

**`full_score` and `full_coverage`** (Epic 7 / Story 41b). `full_score` is the weighted mean over all
five competencies, emitted **only when every competency is final** — one `pending` competency
withholds the number rather than reporting a verdict over the weight that happens to have arrived.
A `not_applicable` competency is settled rather than unknown, so it drops out of the denominator,
the remaining weight is renormalized, and `full_coverage` reports how much of the rubric that score
actually spans: `1.0` normally, `0.70` on a behavioral answer (Technical Depth's `0.30` leaves the
denominator). Both are `null` together. `recommendation` is emitted from the band list above only
once a `full_score` exists; otherwise it stays `delivery-only`, so an unresolved answer never
carries a verdict nobody earned.

At the **session** level, `full_score` and `full_coverage` are each the mean over the answers that
produced them (option A, the same rule as `delivery_score`) — an unresolved answer is skipped, not
counted as a zero, and the two share a denominator so a mixed session reports what it really
covered rather than a flattering 1.0.

The LLM persona review (Epic 7) receives this exact object plus the transcript, fills the `null`
content scores, and writes the hiring-manager-voiced narrative — using this evidence, not inventing new facts.

`narrative` is that prose. The persona is **never asked for a score**, so a model given no
vocabulary for a number has nothing to invent or revise; it is a synthesis of the fields above, and
its voice and rules below are passed to it verbatim. It is `null` whenever the review degrades —
backend down, unusable reply, or these rules not loaded — and a visible absence is preferred to
prose written without the constraints that hold it to the evidence.

## Persona / review voice

The narrative assessment for each answer, written as a hiring manager / principal engineer
would deliver it in a debrief. It is a **synthesis of the scores and evidence above, never
an independent re-judgment** — the model narrates what the graders already decided.

**Voice:** a senior engineer's debrief to a peer: direct, specific, unhedged. Names the
evidence rather than gesturing at it. No praise inflation, no warm-up filler.

**Rules:**
- Never re-score, re-rank, or contradict a competency score you were given.
- Never assert a fact that is not in the evidence lines or the transcript.
- Never praise an answer scored 1 or 2; name the gap and what would close it.
- When a competency was not applicable (no depth on a behavioral question) or could not be
  scored, say so plainly; do not fill the gap with speculation.
- One narrative per answer, not one per competency; say which competency a sentence is about.
- No new facts, no questions back to the candidate, no advice to the interviewer.
