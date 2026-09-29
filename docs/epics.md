# MockMate — Epics & Stories

Ordered so each epic unblocks the next: working skeleton → capture → perception (free) →
heuristic scoring (free) → LLM layer (later). Free/no-LLM path is the default; the LLM is an
upgrade + validation layer, not a dependency.

**How to use with OpenCode:** implement one story per session. Prompt shape:
> "Read docs/epics.md. Implement Epic N, Story X: <name>. Follow AGENTS.md. Plan first."

---

## Epic 1 — Foundation
*Skeleton to build on. Single local user, no auth.*

1. Project setup — `pyproject.toml`, venv, deps, `app.py` Gradio hello-world
2. Data model — JSON schemas for questions, sessions, per-answer results
3. App shell — Gradio tabs: Interview / Results, basic navigation
4. Local storage layout — `data/recordings/` per-session folders, `.gitignore`
5. Config — `.env` for model paths, Ollama host, fps, thresholds file location

## Epic 2 — Interview Session Flow (static)
*Run a full mock interview with canned questions — no AI yet. First demoable slice.*

6. Question bank — JSON with `reference_points` + `depth_notes` (see AGENTS.md schema); seed a few roles/topics
7. Start-interview flow — pick role/type → session created
8. Question presentation UI — show question, countdown timer, next/skip
9. Session state machine — start → in-progress → complete; records answer boundaries
10. Basic post-session summary — questions answered, duration

**← MVP: a clickable interview with no analysis.**

## Epic 3 — Capture & Segmentation
*Record the candidate, split by answer. Required before analysis.*

11. Camera/mic pre-flight — device check screen (Gradio webcam)
12. Record video+audio during each answer
    - Split: 12a recording lifecycle (`models.RawClip` + `capture/recorder.py`);
      12b panel wiring (`ui/interview_panel.py`, Next gate on captured clip, Skip bypasses).
13. **Per-answer segmentation** — save each answer as its own audio+video segment (the processing unit)
    - Split: 13a ffmpeg conversion seam (`capture/convert.py`); 13b segmentation wiring (`capture/segmenter.py`, model/storage, panel trigger).
14. Playback of own recorded segments
    - Split (over 400-line PR cap): 14a per-answer durations + real recorded-answer
      count in the summary; 14b playback UI — dropdown + `gr.Audio`/`gr.Video`
      players wired from `session.answers` (incl. the `converted=False` raw fallback).

## Epic 4 — Voice Analysis (free, no LLM)
*Pre-trained perception + heuristics. Runs per-answer segment.*

15. faster-whisper transcription — text + word timestamps (Metal on M2)
16. Pace / WPM from timestamps
17. Filler-word detection — keyword list on transcript
18. Pause & silence analysis — gaps between word timestamps + VAD
19. Pitch / energy features — librosa F0, RMS
20. Heuristic voice scoring — thresholds from `docs/rubric.md`
    - Split (>400-line PR cap): 20a rubric loader (`scoring/rubric.py`, front-loads Story 29;
      adds machine-readable threshold knobs + weights table parsing); 20b voice→competency
      heuristics and the `AnswerResult` contract (`scoring/heuristics.py`).
21. Surface per-answer voice metrics in results

## Epic 5 — Body Language Analysis (free, no LLM)
*Consume pre-trained MediaPipe outputs. Sample at 5 fps.*

22. MediaPipe landmark extraction per sampled frame (face/pose/hands)
    - Split: 22a extraction + JSONL landmark cache (models, `extract_landmarks`);
      22b segment adapter + Tasks-API engine wiring + pipeline stage.
23. Eye-contact estimate — gaze/head direction → % looking at camera
24. Posture metric — shoulder/spine angle from pose landmarks
25. Gesture/fidget metric — hand movement variance over time
    - Split: 25a measurement (per-transition wrist displacement + pooled
      variance, `measure_gesture` → `BodyMetrics.gesture`); 25b segment adapter
      (`analyze_gesture`) + pipeline stage.
26. Expression signal — OpenFace Action Units (optional)
    - Project note: deliberately skipped (09/24/2026) — least-reliable body
      signal; Presence is covered by eye contact + posture + gesture + voice
      energy. Revisit only if Presence feels thin. Recorded in `docs/issues.md`.
27. Heuristic body scoring — thresholds from `docs/rubric.md`
    - Split: 27a scorer (Presence reads `BodyMetrics`: eye-contact % vs
      `eye_contact_target`, "% frames upright" from `spine_angles_deg` vs
      `posture_angle_ok` + new `posture_upright_frac` knob; band-4 gate is
      framing-tolerant, `score_voice(..., body)` interface); 27b gesture
      (`movement_variance` vs `fidget_variance_max`, incl. TUNE-skip) +
      `score_answer` wiring + pipeline tests + issues.md Story-26 note.
28. Surface per-answer body metrics in results

## Epic 6 — Scoring: Your Model First

### 6a — Heuristic engine (do first, $0)
29. Rubric loader — `scoring/rubric.py` reads thresholds/weights from `docs/rubric.md`
30. Perception → competency scores (Presence, Communication) with evidence
31. Content **flags** (not scores) for Technical/Structure/Ownership — see rubric proxies
32. Aggregation — per-answer → competency rollup; honest `delivery_score`
33. Templated hiring-manager feedback keyed to score bands

**← Complete, free, working product (delivery-only scoring).**

### 6b — Trained classifier (optional, still free)
34. Data prep from public datasets (RAVDESS, CREMA-D, FER2013) — features → labels
35. Train small classifier (SVM / small NN) on Colab/Kaggle free GPU
36. Use own recordings as **test/validation** footage to tune thresholds (not training data)
37. Blend/compare classifier output vs. heuristics

## Epic 7 — LLM Layer (later: validation + content scoring)
*Small local LLM (Ollama). Brings in the content competencies + persona voice.*

38. LLM client — Ollama wrapper; swappable hosted backend behind same interface
39. Structure (STAR) + Ownership scoring — linguistic, small-model-friendly
40. **Reference-anchored depth grading** — grade Technical Depth by coverage of `reference_points`; forbid using knowledge beyond them
    _Split: 40a shared grader seam (refactor), 40b1 rubric bands, 40b2 depth-grading module, 40b3 robustness tests, 40c model + heuristics + pipeline wiring._
41. Persona review — feed transcript + competency scores + evidence; write hiring-manager-voiced narrative using that evidence, not new facts
    _Split: 41a rubric persona voice + rules loader; 41b1 status typing, 41b2 per-answer full score, 41b3 session rollup; 41c1 grade envelope + `AnswerResult.narrative`, 41c2 generator, 41c3 `write_narrative` stage wrapper; 41d pipeline wiring. Prompt-shape assertions deferred to `docs/issues.md` ISSUE-6._
42. LLM-as-checker — independent re-score, diff against heuristic scores (calibration)
43. Results A/B view — your model's score vs. LLM's score side by side

## Epic 8 — Reporting & Progress
44. Full report view — per-question breakdown, clips, metrics, narrative
    _Split: 44a per-answer content competencies + persona narrative + honest per-answer full score; 44b session headline (full score, band, conditional pending suffix)._
45. Interview history list
46. Progress trends across sessions
47. Export report (PDF)

## Epic 9 — Adaptive Interviewer (stretch)
48. LLM-driven follow-up questions from answers
49. Role/JD-tailored question generation
50. Difficulty adaptation based on performance

## Epic 10 — UI Cleanup
*Presentation only. `ui/` (and docs) — no capture, segmentation, pipeline, or scoring change.
The product works; these stories make it pleasant to use. Started 09/29/2026.*

51. Permission-only device check — replace Story 11's record-and-verify pre-flight with a
    permission-only check: mount the capture components so the browser prompts once, and report
    whether permission was granted. Drop the "record a 2–3s clip to verify" step (and the
    cv2/soundfile clip inspection it needed from the UI) — the browser is the authority on whether
    a device is usable, so the app only needs to ask and observe. Unlocks the Start button once
    both permissions are granted.
52. **Per-question tabs with per-tab recording** — restructure the Interview tab so every question
    of the running session is its own tab, and each tab owns its own start-recording control
    (camera/mic starts per tab). Recording stays **per-answer** exactly as today: each tab's take
    produces the same per-answer `RawClip` → segment the pipeline already consumes. A UI
    reorganization, **not** a change to the recording/segmentation model.
    - _Split (over the 400-line PR cap): 52a per-question tab slots — labels, prompts, per-tab
      status, per-tab Next/Skip, tab selection, and one tab group per role; 52b per-tab recording —
      move the webcam into each slot and gate `begin_recording`/`end_recording` per question id._
    - Preserved by contract: the per-answer `RawClip` → segment flow, the `session.py` state-machine
      transitions, the completion state, and everything downstream (analysis reads the same
      per-answer segments). Touches `ui/` only.
53. Interview flow polish — the ergonomics Story 52 leaves rough: role/session lockout while a
    session is live, clear affordance for which question is the live answer, countdown placement,
    keyboard/click affordances, and what happens when the candidate re-orders or revisits a tab.
54. Tame results evidence verbosity — the Results tab's per-answer evidence lists (voice + body
    metrics, competency evidence, narrative) are long enough to bury the verdicts. Keep every fact
    the rubric needs but present it compactly (collapse/expand, tighter copy, cap the visible
    count) so a score can be read at a glance.
55. Results panel density & layout — spacing, column widths, section order, and how the
    per-question sections stack, so a full interview is scannable without hunting.
56. Visual / theming pass — consistent typography, colour, spacing scale, and a dark/light-aware
    palette across both tabs (including state colours for good/weak signals). Last of the six:
    it only makes sense once the layout is settled.

---

### Sequencing notes
- Epics 4 and 5 are independent — parallelize if you want, but voice first (lower risk).
- Stop after 6a for a genuinely usable free tool. Everything past it is upgrade/validation.
- Story 42 is the point of the whole design: use the LLM to *check* your own scoring before trusting it.
- Epic 10 is orthogonal to the rest of the backlog (UI only, no model or capture changes) — its
  stories can be picked up in any order, but they build on each other: 51 before 52 (a lighter
  pre-flight means less to carry into the tabbed layout), 52 before 53–56, and 56 last.
