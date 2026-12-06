---
id: TASK-6
title: >-
  observability: one structured log line per tool call (tool, model, route,
  time, result)
status: Done
assignee: []
created_date: '2026-11-19T21:27:00Z'
updated_date: '2026-12-06T18:01:00Z'
labels:
  - observability
dependencies: []
priority: low
ordinal: 6000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deferred; trigger: fallback rates need regular tracking. One log line per tool call with the tool, the model it resolved to, the route (Z.ai plan or OpenRouter), the time taken and the result would make how-often-does-the-plan-fall-back answerable from the log. server_info counters cover the basics today; the 2026-09-27 fallback question was answered with one pass over the existing log; the week to 2026-10-04 had 4 tool calls in all.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Shipped on branch task6-structured-tool-logging: structured single-line tool_call JSON logging on etzah.core.observability (tool, model, route, duration_ms, result, optional fallback/private_only/error_type/calls), thread-safe ContextVar ToolCallTrace across ModelManager + ConversationOrchestrator + EtzahMCPServer early exits, plus folded 3 TASK-10 manager.py/debate carried lows. Anthropic Sonnet r1 BLOCK (M1 non-dict parameters/pre-trace exceptions + L1/L3/L4/L5/L6) fixed in r2; PR claude-review serves as final cross-family verification.
<!-- SECTION:NOTES:END -->
