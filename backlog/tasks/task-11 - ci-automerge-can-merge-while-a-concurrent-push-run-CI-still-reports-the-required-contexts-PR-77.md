---
id: TASK-11
title: >-
  ci: automerge can merge while a concurrent push-run CI still reports the
  required contexts (PR #77)
status: To Do
assignee: []
created_date: '2026-12-10T17:43:00Z'
labels: []
dependencies: []
priority: low
type: bug
ordinal: 11000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Symptom (PR #77, 2026-12-07): the automerge job wait step saw "All checks passed" and ran gh pr merge, which failed with "the base branch policy prohibits the merge". The merge was attempted 1m14s after the PR opened, while the push-triggered CI run (same head SHA, started 14:13:37Z, finished ~14:15:21Z) was still reporting test (3.12)/test (3.13). The wait step groups workflow runs by workflow_id and keeps only max_by(id), so it saw the green pull_request-triggered run; GitHub ruleset required-check gate counts every check run on the SHA and read the contexts pending -> BLOCKED. Confirmed by re-run: with all runs settled, the same job merged cleanly (a29f465, 2026-12-10).

Fix shape: in .github/workflows/claude-code-review.yml, make the wait step count every run of each workflow on the head SHA (or otherwise wait until no run on the SHA is in progress), not just the latest per workflow. Re-running the failed automerge job is the manual recovery today.

Constraint: a PR that changes this workflow gets no claude-review (the action skips itself), so the owner reads it and merges it by hand (owner ruling 2026-10-27).
<!-- SECTION:DESCRIPTION:END -->
