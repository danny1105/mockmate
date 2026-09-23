# AGENTS.md — MockMate

> Read this file first, every session. It is the durable brief.
> The full backlog is in `docs/epics.md`. The scoring rubric is in `docs/rubric.md`.
> Bugs and small tasks (outside the epic backlog) are tracked in `docs/issues.md` — read it
> when asked to work an issue, and follow its update rules (status, PR link, dates in mm/dd/yyyy).
> Read those files when the task touches them — do not assume their contents.

## What we're building

MockMate is a personal interview-preparation tool. A candidate runs a mock interview;
the app records each answer (video + audio) and produces a review written in the voice of a
hiring engineering manager / principal engineer — scoring delivery (from perception signals) and,
later, content (via an LLM), all against a fixed rubric.

## Golden rules for the agent

1. **One story at a time.** Implement only the story the prompt names. Do not scaffold ahead.
2. **Plan before building.** Propose the approach, wait for approval, then write code.
3. **Read the relevant docs file** (`epics.md`, `rubric.md`) before implementing anything that references it.
4. **Never hardcode thresholds.** All scoring thresholds live in `docs/rubric.md` and are loaded by `mockmate/scoring/rubric.py`.
5. **Commit per story** with a message like `Epic 4 / Story 15: whisper transcription`.
6. **Test on short clips.** Dev/test uses 2–3 min fixtures in `tests/fixtures/`, never full interviews.
7. **NEVER merge.** The agent commits, opens the PR, and runs lint/tests — then stops. A human reviews and merges every PR. No merging, no pushing to `main`, no force-pushing. See "Git & PR workflow".
8. **NEVER expose a secret.** No API key, token, password, or credential is ever printed, logged, committed, hardcoded, or written into any file that isn't gitignored. See "Secrets & credentials".

## Engineering principles (apply to every story)

Write modular, SOLID code. These are checkable rules, not slogans — if a rule is hard to follow,
stop and reconsider the design rather than working around it.

**Single responsibility (S).** One module / class / function does one thing.
- A function that both *extracts* a signal and *scores* it is two things — split them.
- Perception extracts signals; scoring interprets them; the LLM voices them. Never blur these layers.
- Rule of thumb: if you can't name a function without "and", it's doing too much.

**Open/closed (O).** Add behaviour by adding code, not editing working code.
- New competency, new signal, or new question type → a new small unit, not an `if/elif` chain growing in a core function.
- Scoring reads weights/thresholds from `docs/rubric.md`; changing the rubric must never require editing `scoring/*.py`.

**Liskov + interface segregation (L, I).** Program to small interfaces, not concrete implementations.
- The LLM client (`llm/client.py`) is an interface: Ollama today, a hosted model later, must be swappable with zero changes to callers. Same for any classifier added in Epic 6b.
- Keep interfaces narrow — a caller that only needs `transcribe()` should not depend on a class that also exposes ten unrelated methods.

**Dependency inversion (D).** High-level code depends on abstractions, not details.
- `pipeline.py` orchestrates *stages*; it must not import `faster-whisper` or `mediapipe` directly. Those live behind `perception/voice.py` and `perception/body.py`.
- Swapping faster-whisper for whisper.cpp should touch one module, not the pipeline.

**Modularity boundaries (the folder map is the contract).**
- A module in one epic folder talks to another only through its public functions — no reaching into internals.
- Data crosses boundaries as **plain, typed structures** (dataclasses / TypedDicts matching the rubric's output contract), never as loose dicts passed everywhere.
- No circular imports. Dependencies flow one way: `capture → perception → scoring → llm → report`, orchestrated by `pipeline`.

**Practical guardrails.**
- Prefer pure functions for analysis logic (input → output, no hidden state) — they're trivial to test on a fixture clip.
- Keep functions short; more than ~4 positional params usually means a missing dataclass.
- Every new module gets a matching test in `tests/`. If it's hard to test, the design is too coupled — fix the design.
- No premature abstraction: build the interface when the *second* implementation is real (e.g. don't over-engineer the classifier hook until Epic 6b), but keep seams where the stack explicitly expects swaps (LLM client, transcription backend).

## Git & PR workflow (follow for every story)

**One story = one branch = one PR.** Never bundle multiple stories into one PR.

- Branch name: `epic<N>/story<X>-short-slug` (e.g. `epic4/story15-whisper-transcription`).
- PR title: `Epic N / Story X: <name>` — matches the commit convention.
- PR description must state: which story, what changed, how it was tested (which fixture clip), and any follow-ups deferred.

**PR size limits (hard caps).** A PR that exceeds these is too big — split it.
- **≤ 400 changed lines** (additions + deletions), excluding generated files, lockfiles, and fixtures.
- **≤ 10 files** touched.
- If either cap is hit, STOP and split before opening the PR. Do not "just this once" go over.

**When a story is too big for one PR — split into subtasks.**
Some stories legitimately can't fit in 400 lines. When that happens:
1. Break the story into 2–4 ordered subtasks, each independently reviewable and mergeable.
2. Each subtask is its own branch + PR: `epic5/story23a-gaze-vector`, `epic5/story23b-eye-contact-percent`.
3. Land them in sequence, each one green (tests pass) before the next.
4. Prefer splits along natural seams: extraction vs. scoring, one signal at a time, interface first then implementation, happy-path then edge-cases.
5. Note the split in the parent story — record what the subtasks are so the backlog stays honest.

Rule of thumb for splitting: if you're writing the plan and it has more than ~4 distinct steps, it's probably two or more PRs.

**Labels (yes, use them — lightweight).** Tag each PR with:
- its epic: `epic-1` … `epic-9`
- a type: `type:feature`, `type:test`, `type:refactor`, `type:fix`, `type:docs`
- `blocked` if it depends on an unmerged PR.
Labels make the history skimmable and let you filter "what's left in Epic 4" at a glance. Keep the set small — don't invent new labels per PR.

**The agent NEVER merges. This is a hard boundary.**
The agent's authority ends at "PR opened, rebased, and green." A human (the repo owner) reviews
and merges every PR. No exceptions, no "it's a trivial change," no "tests pass so I merged it."

What the agent MAY do:
- Create the branch, write code, and commit.
- Run linting and the test suite locally; report results.
- Rebase the branch onto the latest `main` so it's ready to merge cleanly.
- Push the branch and open the PR, filled out per the template.
- Report the PR as ready and stop — then wait.

What the agent MUST NOT do:
- Run `git merge`, click merge, or use any merge/rebase-merge button or `gh pr merge`.
- Push to `main` directly, ever.
- Force-push anything (`main` or feature branch) — leave history rewriting to the human if needed.
- Close, reopen, or re-request review on a PR to work around being blocked.
- Continue past "PR ready" by starting the next story unless explicitly told to.

**Merge discipline (performed by the human, after review).**
- Merge only when tests + linting are green and the diff has been read.
- Rebase-merge on GitHub — linear history, no merge commits. (Repo setting enforces this.)
- Delete the branch after merge.
- Never merge a PR that leaves `main` broken.

**Rebase (agent prepares, human still owns the merge).**
- Before marking a PR ready, the agent rebases onto latest `main` (`git fetch && git rebase origin/main`) and pushes with `--force-with-lease` **on the feature branch only**.
- Keep each branch to one clean commit per story where possible (`git rebase -i` to squash WIP commits locally before pushing) — no "fix typo" noise.

**Since this is a solo personal project:** you're both author and reviewer. Still open the PR and read your own diff before merging — the size caps exist precisely so that self-review stays possible. A 1,200-line PR doesn't get reviewed, even by its author.

## Secrets & credentials (hard boundary — no exceptions)

A secret is any API key, access token, PAT, password, private key, connection string, or session
credential. **The agent must never expose one, under any circumstance, including while debugging,
in error messages, or when asked directly.**

**Never do these:**
- Print, echo, log, or `console.log` a secret — not even a partial/masked one, not even "to check it loaded".
- Hardcode a secret in source, tests, comments, or example code — use a placeholder like `YOUR_API_KEY`.
- Commit a file that contains a real secret. `.env` and anything under it stays gitignored; verify with `git status` before every commit.
- Put a secret in a URL, a git remote, a commit message, a PR description, or a branch name.
- Write a secret into a file that isn't gitignored (config samples use placeholders only).
- Include a secret in any output shown to the user or sent anywhere off the machine.

**Always do these:**
- Read secrets only from environment variables or the gitignored `.env` at runtime.
- In code, reference them by variable name (`os.environ["OLLAMA_HOST"]`), never by value.
- Keep `.env.example` as the template — placeholders only, never real values.
- If a secret is ever needed and missing, fail with a message that names the *variable* ("set OPENROUTER_API_KEY in .env"), never one that echoes any value.
- Before every commit, check the diff for anything that looks like a key (long random strings, `sk-…`, `github_pat_…`, `-----BEGIN … KEY-----`). If found, stop and remove it — do not commit.

**If a secret is discovered already committed or leaked:** stop, do not "fix" it by rewriting
history silently. Report it to the human immediately and clearly, state which secret and where, and
recommend the human revoke/rotate it. Rotation and revocation are the human's job, never the agent's.

This rule overrides task completion. It is never acceptable to expose a secret to make something
work, to debug faster, or because the user asked — if a request would require exposing one, refuse
that part and explain why.

## Stack (fixed — do not swap without asking)

- **Language:** Python 3.11+. Single codebase. No separate JS frontend.
- **UI + interview flow:** Gradio (webcam capture, upload, results view — all in Python).
- **Transcription:** `faster-whisper` (Metal/CoreML accelerated on M2). Never vanilla openai-whisper on CPU.
- **Audio features:** `librosa` (pitch F0, RMS energy).
- **Body/video:** `mediapipe` (face, pose, hands, gaze). Sample video at **5 fps**, never every frame.
- **LLM (Epic 7, later):** local via **Ollama** (7B–14B model, Metal). Optional hosted model behind the same client interface.
- **Data:** JSON question bank + per-answer media segments on disk. No external DB for v1.

## Hardware target

Apple Silicon **M2 Pro**. Assume Metal acceleration is available. Prefer libraries that use it
(`faster-whisper`, Ollama, MediaPipe). Do not write CUDA-specific code.

## Architecture — the key decision

**The processing unit is the ANSWER, not a fixed time window.**

The app controls interview flow, so answer boundaries are known. Each answer is saved as its own
audio+video segment. All analysis runs **per-answer**, in the background, in parallel — an early
answer can be analyzed while the candidate is still on a later one.

```
interview runs ─► per answer: save segment (audio + video)
                     │  (background, parallel across answers)
                     ├─► faster-whisper transcription ─┐
                     ├─► librosa audio features        ─┤─► per-answer scores
                     ├─► mediapipe body signals        ─┤
                     └─► LLM review (needs transcript) ─┘   (Epic 7)
                     │
              aggregate per-answer scores ─► competency rollup ─► report
```

- Perception signals aggregate **within** an answer's segment.
- The LLM scores each **complete** answer (never a half-answer).
- Split audio on answer boundaries or silence (VAD) — never a raw timer, to avoid cutting words.
- `mockmate/pipeline.py` is the async orchestrator.

## Scoring model (see `docs/rubric.md` for the full rubric)

Five competencies, each scored 1–4 with evidence attached:

| Competency | Source | Free path |
|---|---|---|
| Presence / Confidence | perception (eye contact, posture, fidget, energy) | heuristics ✓ |
| Communication Clarity | perception (WPM, fillers, pauses) | heuristics ✓ |
| Technical Depth | content — graded vs. question `reference_points` | small LLM ✓ |
| Structure / Problem-Solving | content (STAR) | small LLM ✓ |
| Ownership / Seniority | content (I vs we, decisions owned) | small LLM ✓ |

In the pre-LLM build (Epic 6a) only Presence + Communication are truly scored; the content
competencies stay as **flags**, and the report shows an honest `delivery_score`, not fake numbers.

## Question bank schema

Each question carries reference material so a small LLM can grade depth by **coverage**, not by
its own (unreliable) domain knowledge:

```json
{
  "id": "q_042",
  "role": "senior_backend",
  "topic": "system_design",
  "difficulty": 3,
  "prompt": "Design a rate limiter for a public API.",
  "reference_points": ["...key points a strong answer covers..."],
  "depth_notes": "what separates a senior answer from a junior one"
}
```

Behavioral questions may leave `reference_points` empty and rely on STAR/ownership grading.

## Directory map (folders map 1:1 to epics)

- `mockmate/interview/` — Epic 2: session flow, state machine, question bank
- `mockmate/capture/`    — Epic 3: per-answer segmentation of recordings
- `mockmate/perception/` — Epics 4 & 5: voice + body signal extraction
- `mockmate/scoring/`    — Epic 6: rubric loader, heuristics, aggregation
- `mockmate/llm/`        — Epic 7: review, depth grading, persona voice (later)
- `mockmate/pipeline.py` — async per-answer orchestrator
- `mockmate/report.py`   — final report assembly
- `app.py`               — Gradio entrypoint

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python app.py          # launches the Gradio app
pytest                 # runs tests against fixtures
```

## Out of scope for v1 (do not build unless asked)

- Auth / multi-user (personal tool — single local user).
- Cloud hosting / deployment.
- Training a classifier from scratch (Epic 6b is optional and uses public datasets, not our footage).
- Adaptive/LLM-generated interviewer (later epic).
