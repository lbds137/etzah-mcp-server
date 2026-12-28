---
id: TASK-17
title: 'Small leftovers of the December review: app name, SDK floor, log size'
status: Done
assignee: []
created_date: '2026-12-27T23:02:00Z'
updated_date: '2026-12-28T04:24:00Z'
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
- [x] #1 The app name sent to OpenRouter (etzah-mcp) matches the repository name, or a comment says why it differs
- [x] #2 The lowest openai version setup.py allows is one the tests have run on
- [x] #3 tool-calls.log has a size limit that keeps the newest lines, or the card records why not
- [x] #4 Two provider clients built at the same moment can't pick up OPENAI_* values: the hiding and the build are under one lock, with a test (PR #138 review, 1)
- [x] #5 Only a missing status, 408 or 504 counts as a timeout by its text, and a 400 that mentions a timeout has a test (PR #138 review, 2)
- [x] #6 ProviderTimeoutError no longer says both never retry and is_retryable=True (PR #138 review, 3)
- [x] #7 A whole number sent as 5.0 passes an integer argument (PR #138 review, 4)
- [x] #8 docs/configuration.md says the one retry can be billed twice (PR #138 review, 5)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- #1: the app name and the referer URL now both say `etzah-mcp-server`; the old URL led to a page that does not exist.
- #2: the floor is `openai>=3.0.0`. The whole suite ran on 3.0.0; no 1.x or 2.x version was tried.
- #3: at 10 MB the file becomes `tool-calls.log.1`. Python's rotating handler was not used: several servers share the file, and one that missed another's rotation would rotate again and drop recent lines.
- #4 to #8: done as written, each with a test except the documentation line.
- `docs/local/next-pr-lows.md` had no open lines to take along.
<!-- SECTION:NOTES:END -->
