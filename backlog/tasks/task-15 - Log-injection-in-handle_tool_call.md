---
id: TASK-15
title: Log injection in handle_tool_call
status: In Progress
assignee:
  - etzah
created_date: '2026-12-18T02:58:00Z'
updated_date: '2026-12-18T03:36:00Z'
labels:
  - observability
  - security
dependencies: []
priority: medium
ordinal: 15000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The logger.info(f"Executing tool: {tool_name}") call in handle_tool_call prints the raw, unbounded tool_name BEFORE validation (currently at src/etzah/main.py:417; that line number drifts on any edit above it), so a crafted JSON-RPC request can forge fake log lines in the line-parsed JSON log — same injection class PR #118 fixed for the initialize log (_bounded_echo + !r at the call site). The second copy near line 464 (No model manager; retrying credential load before running ...) logs only names that passed registry lookup, and registered names are [A-Za-z0-9_-], so it is harmless as-is. Fix shape: log after validation, or render it {_bounded_echo(tool_name)!r} like the initialize site does. Promote when: the next PR touching main.py tool-call logging, or the next security sweep (also findable by the security label). Found in the PR #118 review (finding 3, pre-existing — filed, not carried, because the class is security/data-touching); anchor-and-label fixes from the PR #119 review.
<!-- SECTION:DESCRIPTION:END -->
