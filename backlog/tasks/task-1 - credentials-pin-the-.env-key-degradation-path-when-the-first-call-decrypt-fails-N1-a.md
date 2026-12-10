---
id: TASK-1
title: >-
  credentials: pin the .env-key degradation path when the first-call decrypt
  fails (N1-a)
status: Done
assignee: []
created_date: '2026-11-19T21:27:00Z'
updated_date: '2026-12-10T17:57:00Z'
labels:
  - credentials
  - deferred
dependencies: []
priority: medium
ordinal: 1000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deferred; trigger: the next unit touching credentials or initialize. Pin with a test that a .env-introduced key whose decrypt fails at the first tool call leaves the ModelManager building from the .env key (and fix the behavior if the pin fails). Source: PR #43 review note N1, 2026-11-11. Behavior verified by code-reading only, not runtime-confirmed.

Parking amended 2026-12-03 (Lila, via AUQ; Deck concurrence): promote on the FIRST of — the next unit touching credentials or initialize, OR Etzah's queue is empty (no To Do/In Progress tasks and no open PRs in this repo) after the z.ai week reset (Thu 2026-12-10 11:46 EST / 16:46 UTC).
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Done via PR (branch credentials-n1-followups, 2026-12-10): pinned by test_credentials_dotenv_key_degradation_on_failed_first_call_decrypt — .env-introduced OPENROUTER_API_KEY defers at initialize, the first tool call retries, the decrypt fails (keys.cred present, returncode 1), and ModelManager is still built from the .env key. Runtime-verified (was code-read only).
<!-- SECTION:NOTES:END -->
