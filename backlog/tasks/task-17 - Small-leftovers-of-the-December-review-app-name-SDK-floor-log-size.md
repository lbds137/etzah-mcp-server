---
id: TASK-17
title: 'Small leftovers of the December review: app name, SDK floor, log size'
status: To Do
assignee: []
created_date: '2026-12-27T23:02:00Z'
updated_date: '2026-12-27T23:13:00Z'
labels: []
dependencies: []
priority: low
ordinal: 17000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three small things found while fixing the review of 2026-12-27.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The app name sent to OpenRouter (etzah-mcp) matches the repository name, or a comment says why it differs
- [ ] #2 The lowest openai version setup.py allows is one the tests have run on
- [ ] #3 tool-calls.log has a size limit that keeps the newest lines, or the card records why not
- [ ] #4 Two provider clients built at the same moment can't pick up OPENAI_* values: the hiding and the build are under one lock, with a test (PR #138 review, 1)
- [ ] #5 Only a missing status, 408 or 504 counts as a timeout by its text, and a 400 that mentions a timeout has a test (PR #138 review, 2)
- [ ] #6 ProviderTimeoutError no longer says both never retry and is_retryable=True (PR #138 review, 3)
- [ ] #7 A whole number sent as 5.0 passes an integer argument (PR #138 review, 4)
- [ ] #8 docs/configuration.md says the one retry can be billed twice (PR #138 review, 5)
<!-- AC:END -->
