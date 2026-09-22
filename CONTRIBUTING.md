# Contributing

**The authoritative rules live in [`AGENTS.md`](./AGENTS.md).** This file is a short,
GitHub-facing summary — if anything here disagrees with `AGENTS.md`, `AGENTS.md` wins.

## Workflow in brief
- **One story = one branch = one PR.** Branch: `epic<N>/story<X>-slug`. Title: `Epic N / Story X: <name>`.
- **PR size caps:** ≤ 400 changed lines, ≤ 10 files. Over the cap → split the story into ordered subtasks (`story23a`, `story23b`), each its own PR.
- **Agents never merge.** The AI agent commits, rebases, opens the PR, and runs lint/tests — then stops. A human reviews and merges. Agents never push to `main` or force-push.
- **Rebase workflow.** Rebase onto `origin/main` before a PR is marked ready; merge via rebase-merge (human, after review). Linear history, no merge commits.
- **Labels:** `epic-1`…`epic-9`, `type:feature|test|refactor|fix|docs`, `blocked`.
- **Green before merge:** `pytest` must pass; never leave `main` broken.
- **Thresholds** live in `docs/rubric.md`, never hardcoded in code.

See `AGENTS.md` → "Git & PR workflow" and "Engineering principles" for the full detail.
