# MockMate — Issues & Tasks

A living tracker for bugs, cleanups, and small tasks that fall outside the numbered epic
backlog in `docs/epics.md`. Anyone (human or agent) can add an issue here; the agent picks one,
works it under the normal one-branch-one-PR workflow, and **keeps this file updated**.

> Scope note: big features go in `docs/epics.md`. This file is for bugs, polish, tech-debt, and
> small standalone tasks. If a task is really an epic story, it belongs in `epics.md`, not here.

---

## How the agent uses this file (rules)

1. **Picking:** work only the issue the human names (e.g. "do ISSUE-3"). Do not pick issues on your own initiative unless asked.
2. **On starting an issue:** set its **Status** to `In progress`, fill **Started** with today's date in `mm/dd/yyyy`, and note the branch name.
3. **On opening the PR:** set **Status** to `In review`, fill **PR** with the PR URL (or `#number`), and fill **Updated** with today's date.
4. **Never set an issue to `Done` yourself.** Only the human marks `Done` after merge — mirroring the never-merge rule. The agent's furthest status is `In review`.
5. **Dates:** always `mm/dd/yyyy`. Use the real current date; do not guess or copy an old one.
6. **Editing this file counts toward the PR.** Update the issue entry in the same PR that does the work, so the tracker and the code move together.
7. **Adding a new issue:** append under "Open" with the next `ISSUE-N` id, a clear title, a short description, **Reported** date, and Status `Open`. Do not renumber existing issues.
8. One issue = one branch = one PR, same size caps and rules as `AGENTS.md`. If an issue is too big, split it into sub-issues (`ISSUE-N-a`, `ISSUE-N-b`) and note the split.

**Status values:** `Open` → `In progress` → `In review` → `Done` (human-only) · or `Won't fix` (with a reason).

**Entry template (copy when adding a new issue):**
```
### ISSUE-N — <short title>
- **Status:** Open
- **Priority:** Low | Medium | High
- **Area:** <e.g. results UI, scoring, capture>
- **Reported:** mm/dd/yyyy
- **Started:** —
- **Updated:** —
- **Branch:** —
- **PR:** —
- **Description:** <what's wrong / what to do, and how to verify it's fixed>
- **Notes:** <optional: decisions, links, related issues>
```

---

## Open

### ISSUE-1 — Raw float precision leaks into Results UI
- **Status:** In review
- **Priority:** Low
- **Area:** results UI (results_panel.py)
- **Reported:** 09/23/2026
- **Started:** 09/23/2026
- **Updated:** 09/23/2026
- **Branch:** issue-1-float-formatting
- **PR:** https://github.com/danny1105/mockmate/pull/31
- **Description:** Voice metrics render with full float precision, e.g. "longest 1.9100000000000001s" and "0.98s". Round durations and derived ratios to a sensible precision (1–2 decimals) at the display layer only — do not change the stored metric values. Verify: complete an interview, open Results, confirm all durations/ratios display as clean numbers (e.g. "1.91s", "energy 0.014 RMS", "half2/half1 1.40").
- **Notes:** Cosmetic. Introduced/observed after Epic 4 Story 21. Display-only fix; scoring math is correct.

### ISSUE-2 — UI issues observed during Epic 3 (needs itemizing)
- **Status:** Open
- **Priority:** Medium
- **Area:** interview + results UI
- **Reported:** 09/23/2026
- **Started:** —
- **Updated:** —
- **Branch:** —
- **PR:** —
- **Description:** Several UI rough edges were noticed during Epic 3 (recording/playback) but not written down at the time. TODO for the human: itemize the specific problems here (each as its own sub-issue or a checklist) before an agent picks this up — an agent should not guess what the problems are. Once itemized, this becomes a focused UI-cleanup task.
- **Notes:** Placeholder to capture the "too many UI issues" flagged in Epic 3. Fill in specifics before assigning.

---

## Backlog / observations (not yet actionable bugs)

These are calibration/tuning notes to revisit with real interview data — NOT bugs to fix now.
Promote one to an `Open` ISSUE only after deciding it needs a change.

- **Epic 5, Story 26 (expression / OpenFace Action Units) — deliberately skipped (closed decision, not a pending task).** Least-reliable body signal (needs add-on solver + calibration; OpenFace is not in the stack) and Presence is already covered by eye-contact + posture + gesture + voice energy (Story 27). Revisit only if Presence feels thin after several real interviews. Decided 09/24/2026 when Story 27 went in.
- **Conservative Communication banding.** Scoring uses "worst signal drives the band" (min of subscores). Observed effect: a single slightly-off signal (e.g. 99 WPM, just under the 110 band-3 floor) caps Communication at 2 even when fillers/pauses are clean. May be too harsh; revisit after several real interviews — possible alternatives: averaging subscores, or a softer floor. Tuning point flagged at Epic 4 Story 20. (Threshold knobs live in `docs/rubric.md`.)
- **Short-answer metric volatility.** Very short answers (~20s) make per-minute rates (fillers/min especially) and WPM swing widely and read as less meaningful. Not a bug — just don't over-read scores from short test answers. Re-evaluate with 1–2 minute real answers.

---

## Done

_(Human moves issues here after merge, keeping the PR link and a Completed date.)_
