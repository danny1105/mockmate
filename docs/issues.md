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

### ISSUE-3 — MediaPipe 1.x hard-crashes the app (SIGABRT) in HolisticLandmarker on macOS arm64
- **Status:** In review
- **Priority:** High
- **Area:** perception (body.py) + dependencies
- **Reported:** 09/24/2026
- **Started:** 09/24/2026
- **Updated:** 09/24/2026
- **Branch:** issue-3-mediapipe-pin
- **PR:** https://github.com/danny1105/mockmate/pull/41
- **Description:** Background analysis kills the whole process with SIGABRT (exit 134 — a fatal CHECK, not a catchable Python exception) on the first `HolisticLandmarker.detect_for_video`. Root cause: `pyproject.toml` pins `mediapipe>=0.10` with no upper bound, and pip resolved 1.0.1; the 1.0.x macOS arm64 wheel builds the Metal GPU path into the vision Tasks' detection subgraph while the Python Task runner never registers the Metal service → `graph_service.h:139 Check failed: service_ Service is unavailable` inside `DrishtiMetalHelper initWithCalculatorContext:` → `TensorsToDetectionsCalculator::Open()`. Fix: pin `mediapipe~=0.10.35` (0.10.35 has an official `macosx_11_0_arm64` wheel; the Tasks `HolisticLandmarker` VIDEO API is unchanged in 0.10.x, so `mockmate/perception/body.py` needs no code change). Verify: (1) reinstall; (2) build the engine via `_build_engine` and run one detect on a synthetic frame — must return instead of aborting; (3) full `pytest` suite still green; (4) one real 2–3 min converted segment completes `analyze_session` end-to-end (body stages included) without crashing.
- **Notes:** Evidence gathered 09/24/2026 before this was written — deliberately not guess-and-checked:
  - *(b) "force GPU→CPU delegate" is NOT a fix:* reproduced the identical abort with `delegate` unset, with `delegate=Delegate.CPU` explicit, and with the default (which already maps to CPU via `to_ctypes()` → 0). The task-level `BaseOptions.delegate` does not control the subgraph's Metal path.
  - *(c) thread is NOT the cause:* reproduces identically on the main thread and in the background-analysis thread shape.
  - *(a) the cv2/av duplicate-`libavdevice` warning is NOT the cause:* reproduces in a process that never imports cv2 or av (pure NumPy frame). It remains a separate real hazard though — `av==18.1.0` + `opencv-python==5.0.0.93` + `opencv-contrib-python==5.0.0.93` (pulled by mediapipe) all bundle libav* — track as a follow-up cleanup, not this crash.
  - Known upstream regression: multiple projects pin mediapipe ≤ 0.10.35 specifically because 1.0.0/1.0.1 abort on macOS arm64 like this on every delegate and every running mode.
  - `delegate=Delegate.GPU` yields a catchable Python `RuntimeError` (TFLGpuDelegate Metal buffer bind) — GPU is unsupported on macOS (BaseOptions docstring: "GPU support is currently limited to Ubuntu platforms"); never set it.
  - 0.10.35's wheel metadata leaves `numpy` and `opencv-contrib-python` unpinned; verify install coexists with our `opencv-python`/`av` pins (the duplicate-libav follow-up may need aligning these).
  - Verification (09/24/2026, fix applied): repro builds the engine and runs one detect with no abort (`exit 0`); `pytest` 402 passed / 1 skipped; real 141.6 s clip through `analyze_session` completes end-to-end — 708 frames extracted via MediaPipe, full transcription (398 words), voice + scoring produced. Body signals report 0 measurable frames because the synthetic fixture has no human subject (expected); first real-landmark confirmation wants the owner's own 2–3 min recording.
  - Also fixed while investigating: `.gitignore`'s `models/` line had a trailing `# comment`, which git treats as part of the pattern (comments must start at column 0) — so `models/holistic_landmarker.task` was NOT actually ignored and an accidental `git add .` would commit a 13 MB asset. Line moved to a comment + bare `models/`. Uncommitted in the working tree; pick it up with this issue's PR or the next one touching housekeeping.

### ISSUE-4 — cv2 and av both bundle libavdevice (duplicate FFmpeg symbols)
- **Status:** Open
- **Priority:** Low
- **Area:** dependencies
- **Reported:** 09/24/2026
- **Started:** —
- **Updated:** —
- **Branch:** —
- **PR:** —
- **Description:** At analysis startup, an objc runtime warning fires: cv2 and av (PyAV) both bundle `libavdevice` (and other FFmpeg libs) into the same process, and duplicate symbol tables "may cause mysterious crashes". Current state: `av==18.1.0` installed; `opencv-python` pinned by the project; `mediapipe` pulls `opencv-contrib-python` (a second cv2 namespace) — three overlapping FFmpeg bundles. Not implicated in ISSUE-3's Metal abort (that crash reproduces in a process that never imports cv2 or av), but it is a real race for other decode paths. Verify: no "duplicate libavdevice" runtime warning at app startup or during first analysis. Fix likely: reduce to one FFmpeg provider (drop the redundant opencv variant / pin `av`) when next touching dependencies.
- **Notes:** Discovered 09/24/2026 while investigating ISSUE-3. Deliberately separate from that crash so each root cause is tracked on its own.

### ISSUE-5 — Second answer's landmark extraction raises "timestamp must be monotonically increasing"
- **Status:** In review
- **Priority:** High
- **Area:** perception (body.py)
- **Reported:** 09/24/2026
- **Started:** 09/24/2026
- **Updated:** 09/24/2026
- **Branch:** issue-5-monotonic-landmark-timestamps
- **PR:** https://github.com/danny1105/mockmate/pull/42
- **Description:** With ISSUE-3's pin applied (MediaPipe actually runs), a real multi-answer session crashes on the SECOND answer's landmark extraction: `ValueError: Input timestamp must be monotonically increasing` from `detect_for_video` in `extract_landmarks`. Root cause (investigated + reproduced live 09/24/2026): `_build_engine` caches ONE process-wide `HolisticLandmarker` (`lru_cache(maxsize=1)`) and, in `RunningMode.VIDEO`, that graph remembers the last `timestamp_ms` it handled and demands strictly-increasing values. Each answer's extraction restarts its own counter at 0 (`round(index * 1000 / fps)`), so the second answer feeds the shared engine a timestamp ≤ the first answer's last — exactly the regression the stateless test fakes (fresh per test) and single-answer E2E clips never exercised. The popular "VFR / degenerate fps metadata" theory was investigated and disproven: a sweep of the formula across fps 0.1–1e6 and real ffmpeg 1000-fps/VFR webms produced only monotonic timestamps (minimum sampled spacing ≈ 133 ms), so container metadata is a red herring for this error. Fix: wrap the cached engine in `_MonotonicEngine` — a duck-typed `detect_for_video` adapter that owns the monotonic floor (passes the caller's candidate through while it advances, else emits `floor + 1`) — so timestamps stay strictly increasing across answers for the engine's whole lifetime. Verify: (1) the live repro — two `extract_landmarks` calls on one shared engine over two clips — completes without raising; (2) new hermetic tests: shared-engine cross-answer monotonicity (fake raises exactly like VIDEO mode) and a clip with degenerate fps metadata; (3) full `pytest` + `ruff` green.
- **Notes:** Chose the wrapper over attaching a `_mockmate_ts_floor` attribute to the MediaPipe object — state lives on our own adapter, not the library's. Depends on ISSUE-3 (merged in #41) to reach the engine on real clips.

### ISSUE-7 — Pipeline tests reach a live Ollama instead of staying hermetic
- **Status:** In review
- **Priority:** Medium
- **Area:** tests (pipeline)
- **Reported:** 09/28/2026
- **Started:** 09/28/2026
- **Updated:** 09/28/2026
- **Branch:** issue-7-offline-llm-guard
- **PR:** https://github.com/danny1105/mockmate/pull/66
- **Description:** Eight tests in `tests/test_pipeline.py` call `analyze_answer` / `analyze_session` without an `llm_client`, so the Epic 7 stages fall through to the cached `get_client()` and make **real** requests to whatever Ollama is running on the developer's machine. Measured: with the live server the suite takes ~65s; with the backend forced offline it takes ~33s, so roughly half the wall-clock is model I/O that asserts nothing. The suite still passes 626/626 offline, so none of the eight depend on real model output — they trigger a pointless network round-trip and would be slow or failing on a machine with no server. Affected: `TestAnalyzeAnswer::{test_idempotent_when_already_analyzed, test_skips_pitch_energy_for_unconverted, test_transcribes_and_fills_voice_metrics}`, `TestAnalyzeSession::test_enriches_and_scores_all_answers`, and all four `TestBodyStage` tests — reaching `llm.review` and `llm.depth` (and, after Story 41d, `llm.persona`). Fix: inject the existing fakes (`FakeLLMClient` / `ProseLLMClient`) in each of the eight, or add an autouse fixture that patches the three modules' `get_client` so no test can reach a real backend by omission. Verify: full `pytest` passes with no Ollama running and the run time drops back to ~33s.
- **Notes:** Pre-existing since Story 39/40 — the content stages have always called `get_client()` when `llm_client` is None. Found during Story 41d, when the new persona call pushed `TestBackgroundAnalysis::test_starts_daemon_thread_and_returns_it` past its 5s join; that one test was fixed in #61 (it now injects a fake), the other seven were deliberately left alone as out of scope. Breaks the hermetic-test pattern the other suites hold to, and makes results depend on local machine state.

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

### ISSUE-6 — Persona prompt-shape assertions deferred out of Story 41c (regression guards unwritten)
- **Status:** Done
- **Priority:** High
- **Area:** llm (persona.py)
- **Reported:** 09/28/2026
- **Started:** 09/28/2026
- **Updated:** 09/28/2026
- **Completed:** 09/28/2026
- **Branch:** issue-6-persona-prompt-shape-assertions
- **PR:** https://github.com/danny1105/mockmate/pull/65
- **Description:** Story 41c landed `mockmate/llm/persona.py` across three PRs (#58 41c1 envelope + `AnswerResult.narrative`, #59 41c2 generator, #60 41c3 `write_narrative` wrapper). The generator's **prompt-shape** assertions were deferred to keep each PR under the 400-line cap, and were **not written anywhere** — the shipped safety tests cover no-score-requested and degradation, but nothing pinned what the prompt actually *contains*. Four assertions: (1) **`persona_voice` and every `persona_rules` entry reach the prompt verbatim** — the regression guard that matters; without it a refactor of `_persona_prompt` or a reworded loader could silently drop the faithfulness constraints and every test would still pass, so the model would be asked for a debrief with nothing holding it to the rubric. (2) **All five competencies are rendered**, including absent ones, with `NOT_APPLICABLE` ("not applicable") and `PENDING` ("not scored") worded distinctly — rule 4 requires the narrative to *say* when a competency did not apply or could not be scored, and the model has nothing to notice if they are dropped. (3) **Partial-coverage phrasing** — when `full_coverage < 1.0` the overall line states it was scored over a subset, which is how a behavioral answer's 0.70 coverage stops reading as a full 1–4 score. (4) **Budget/temperature client contract** — `max_tokens == 512` with the shared `temperature == 0.1`. Verified: 4 new test classes in `tests/test_persona.py`, no production change, `pytest` 659 passed + `ruff` green.
- **Notes:** Tracked deliberately rather than left as a passing mention, because (1) is a real regression guard, not polish. Deferred during the 41c function-boundary split (#59) purely for the line cap — the tests were written and passing at the time, then held out of the PR. Sequence: 41d (wire `write_narrative` into `analyze_session`) first, then this slice. Keep the ≤400-line cap; if the four assertions do not fit in one PR, split by assertion group, not by dropping (1).
- **Notes (resolution):** All four assertions fit one PR (237 changed lines, 2 files, merged as #65), so the split guidance went unused. The headline guard is a *pair*: the shipped rules must arrive verbatim **and** the prompt must echo whatever rubric it is handed — a 1-rule sentinel proves the builder is wired to `persona_rules` and not to a hardcoded copy, which a "are the six shipped rules present" check cannot. Verified by seeding 8 regressions into `persona.py` (hardcoded rules, re-worded rules, merged NOT_APPLICABLE/PENDING, dropped coverage clause, dropped absent competencies, dropped evidence, wrong token budget/temperature, constraints moved after the graded result) — each one fails at least one new test. No production change.
- **Follow-up (not filed):** `persona.py:121` gates the partial-coverage note on `full_coverage < 1.0` but renders it `{:.0%}`, so a coverage of 0.999 would print "scored over 100% of the rubric — some competencies did not apply". Unreachable with the shipped weights (only 1.0/0.85/0.80/0.70/0.65/0.50 are reachable), so a latent wart rather than a live bug; deliberately left untested and unfixed. Promote to an issue if a future rubric's weights make it reachable.
