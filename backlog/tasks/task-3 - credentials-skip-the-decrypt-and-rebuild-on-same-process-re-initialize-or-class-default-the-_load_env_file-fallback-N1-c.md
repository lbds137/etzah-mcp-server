---
id: TASK-3
title: >-
  credentials: skip the decrypt-and-rebuild on same-process re-initialize, or
  class-default the _load_env_file fallback (N1-c)
status: Done
assignee: []
created_date: '2026-11-19T21:27:00Z'
updated_date: '2026-12-10T17:57:00Z'
labels:
  - credentials
  - deferred
dependencies: []
priority: low
ordinal: 3000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deferred; trigger: the next unit touching credentials or initialize. Either skip the decrypt-and-rebuild on a same-process re-initialize when the orchestrator already exists, or replace the test-only hasattr fallback in _load_env_file with a class-level default. Source: CI review of PR #43, findings 1-2. Known edge, accepted 2026-11-11 (finding 1): in a credential-only setup a same-process re-initialize treats the credential-set key as pre-startup, decrypts again (about 3 s) and rebuilds the manager and orchestrator; rare, because reconnects are new processes.

Parking amended 2026-12-03 (Lila, via AUQ; Deck concurrence): promote on the FIRST of — the next unit touching credentials or initialize, OR Etzah's queue is empty (no To Do/In Progress tasks and no open PRs in this repo) after the z.ai week reset (Thu 2026-12-10 11:46 EST / 16:46 UTC).
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Done via PR (branch credentials-n1-followups, 2026-12-10): option (a) shipped — handle_initialize skips _load_credentials + _initialize_model_manager when self.orchestrator already exists (info log); orchestrator-None keeps the full path (recovery preserved). Companion test verified RED before the change and green after. Option (b) declined: replacing the test-only hasattr fallback in _load_env_file with a class-level default would share one class-level mutable set across bare __new__ instances (each update() mutating the class attribute) — worse than the guard.
<!-- SECTION:NOTES:END -->
