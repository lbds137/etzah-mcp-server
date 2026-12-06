---
id: TASK-5
title: 'conversations: persist conversation sessions across a reconnect'
status: Done
assignee: []
created_date: '2026-11-19T21:27:00Z'
updated_date: '2026-12-06T17:12:00Z'
labels:
  - tools
dependencies: []
priority: low
ordinal: 5000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deferred; trigger: multi-turn conversations become a regular habit. Conversation sessions live in memory, so /mcp -> Reconnect ends them; saving them to a small file under ~/.claude-mcp-servers/etzah/ would keep them. Checked 2026-09-27 and 2026-10-04: 11 starts and 2 continues, all on 2026-09-24 rollout testing, none since. 2026-12-06: owner go-ahead to work the queue (via Deck relay) - promote to To Do on start. Path above corrected from the pre-rename council name on 2026-12-06.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Shipped on branch task5-persist-conversations: disk-backed SessionManager (~/.claude-mcp-servers/etzah/sessions.json, ETZAH_SESSIONS_FILE override), atomic 0600 writes, bounded multi-process flock locking, corrupt-store backup before overwrite, monotonic private_only persistence in conversation/debug tools, and test isolation fixture. Fresh-context Anthropic Sonnet review r1 BLOCK (M1 root-safe test guard + Lows fixed in r2), r2 PASS (3 lows carried to docs/local/next-pr-lows.md).
<!-- SECTION:NOTES:END -->
