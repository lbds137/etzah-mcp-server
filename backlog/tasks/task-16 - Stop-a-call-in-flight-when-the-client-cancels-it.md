---
id: TASK-16
title: Stop a call in flight when the client cancels it
status: To Do
assignee: []
created_date: '2026-12-27T23:02:00Z'
labels: []
dependencies: []
priority: medium
ordinal: 16000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The server reads one message, runs the tool to the end, then reads the next, so it never sees a cancel while a call runs. The call goes on, and bills, until it ends or times out; docs/configuration.md says so. Needs a reader beside the running call, a cancel signal that reaches the providers (closing the HTTP request, ending a local CLI) and no reply to a cancelled request. A cancelled OpenRouter call may still be billed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A cancel sent during a model call ends that call and frees the server for the next message
- [ ] #2 A test covers a cancel that arrives just as the reply does
<!-- AC:END -->
