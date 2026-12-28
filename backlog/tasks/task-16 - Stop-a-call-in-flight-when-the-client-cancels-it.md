---
id: TASK-16
title: Stop a call in flight when the client cancels it
status: Done
assignee: []
created_date: '2026-12-27T23:02:00Z'
updated_date: '2026-12-28T04:42:00Z'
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
- [x] #1 A cancel sent during a model call ends that call and frees the server for the next message
- [x] #2 A test covers a cancel that arrives just as the reply does
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Follows the MCP specification 2026-07-28, basic/patterns/cancellation: no reply to a cancelled request; a cancel for an unknown or finished id, or for `initialize`, is ignored.
- One thread reads stdin; one worker thread runs the requests in order and is the only one that writes to stdout. The reply and the cancel race for the request's entry in one table, so exactly one of them wins (`json_rpc.py`).
- `cancellation.py` carries the signal to the providers. Each remote call has its own connection, which the cancel shuts down; a local CLI's process group is killed. No retry and no fallback follows.
- The end of input cancels model calls too, since nobody is left to read the answer. Requests that need no model are still answered.
- A cancelled first message removes the conversation it was starting; a cancelled later message leaves the conversation as it was.
- Whether a provider stops working, or billing, when its connection closes is up to the provider and was not tested; the log says such a call may still be billed.
- The five small points of the PR #140 review are done here as well.
<!-- SECTION:NOTES:END -->
