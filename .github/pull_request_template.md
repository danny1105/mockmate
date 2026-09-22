<!-- Title format: "Epic N / Story X: <name>" -->

## Story
<!-- Which epic + story (or subtask). Link docs/epics.md if helpful. -->
Epic _ / Story _:

## What changed
<!-- Short summary of the change. One story only — do not bundle. -->

## How it was tested
<!-- Which fixture clip / test. Paste the relevant `pytest` result. -->
- [ ] `pytest` green (smoke test passes)
- [ ] Tested against fixture:

## Checklist
- [ ] One story = this one branch = this one PR
- [ ] ≤ 400 changed lines and ≤ 10 files (else: split into subtasks)
- [ ] Rebased onto latest `main` (linear history, no merge commit)
- [ ] Branch is one clean commit (or a few deliberate ones)
- [ ] Labels set: `epic-N`, `type:*`, `blocked` if applicable
- [ ] No new hardcoded thresholds (they live in `docs/rubric.md`)
- [ ] Follows the engineering principles in `AGENTS.md`

## For the reviewer (human merges this — the agent must not)
- [ ] Diff read and approved by repo owner
- [ ] Ready to rebase-merge

## Deferred / follow-ups
<!-- Anything intentionally left out, and why. -->
