---
id: TASK-12
title: 'tests: replace vendor-prefixed fixture key strings with plain non-vendor ones'
status: To Do
assignee: []
created_date: '2026-12-10T17:45:00Z'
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
