---
id: TASK-12
title: 'tests: replace vendor-prefixed fixture key strings with plain non-vendor ones'
status: Done
assignee: []
created_date: '2026-12-10T17:45:00Z'
updated_date: '2026-12-14T00:36:00Z'
labels: []
dependencies: []
priority: low
type: chore
ordinal: 12000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
GitGuardian flags vendor-prefixed fake keys even in test fixtures. Replace the prefix-carrying fixture strings with plain non-vendor ones, and grep for any others while there:

- tests/unit/test_etzah/test_credentials.py:15 — SECRET = "sk-test-secret-value"
- tests/unit/test_main.py:530 and :575 — "sk-test" values for OPENROUTER_API_KEY
- tests/unit/test_etzah/test_cli_providers.py:189 — "sk-or-secret"

Found while reving the credentials-n1 bundle spec (revision 7 of .claude/dispatch/credentials-n1-bundle.md); lines verified against main @ a29f465 on 2026-12-10.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Replaced all vendor-prefixed fixture key strings with plain non-vendor values across test_credentials.py (test-secret-value), test_main.py (2x test-key-123), and test_cli_providers.py (or-secret and github-secret, the latter found by repo-wide grep). Also folded PR #83 claude-review Low 1 in tests/unit/test_main.py (single whole-test monkeypatch.setattr for _load_env_file in the three credentials-named tests).
<!-- SECTION:NOTES:END -->
