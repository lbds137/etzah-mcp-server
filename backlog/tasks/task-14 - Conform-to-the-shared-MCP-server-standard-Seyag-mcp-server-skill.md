---
id: TASK-14
title: Conform to the shared MCP server standard (Seyag mcp-server skill)
status: Done
assignee:
  - etzah
created_date: '2026-12-17T23:13:00Z'
updated_date: '2026-12-18T03:05:00Z'
labels:
  - mcp
  - standards
dependencies: []
priority: medium
ordinal: 14000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Lila 12-17 18:12: one standard for all MCP development, and the MCPs we build brought in line with it. Seyag is writing an mcp-server skill (tool naming and descriptions, schemas, error results vs exceptions, transport, logging to stderr only, timeouts, tests). Once it merges: audit Etzah against it, file each gap as a checklist item here, fix them in PRs. Blocked until the skill lands; Deck tells this repo when it does.
<!-- SECTION:DESCRIPTION:END -->

## Comments

<!-- COMMENTS:BEGIN -->
author: etzah
created: 2026-12-18T03:05:00Z

---

Closed 2026-12-18 UTC: all six audit gaps fixed in PR #114 (error channels, no-param schemas, UTF-8 stdio) and PR #115 (dual-era protocol, server/discover, -32022). The deferred item (schema validation of arguments) keeps its recorded trigger.

---
<!-- COMMENTS:END -->

## Audit vs the standard (2026-12-17 EST, skill @ a7b05fcf, etzah @ f27bdd8)

Method: full reads of `json_rpc.py`, `main.py`, `core/orchestrator.py`, `tools/base.py`;
runtime dump of all 18 registered tool definitions; greps for stdout hazards, logging
handlers, timeout wiring, test coverage. Spec grounding for §10: MCP spec
2026-07-28 `basic/versioning` + `server/discover`.

### Conformant as-is (no change)
- [x] §1 tool design: 18 names conform to `[A-Za-z0-9_-]`, unique, 1–128 (runtime-verified); every inputSchema is a valid JSON Schema object, no nulls; capability `{"tools": {}}` is correct for a static tool set (no listChanged notifications sent); no `annotations`/`title` — optional fields, nothing to add.
- [x] §3 execution-error shape: `_tool_error` builds `{content:[{type:text,…}], isError:true}` correctly.
- [x] §4 stdio transport: only MCP messages reach stdout, via one-line `json.dumps` writes (`json_rpc.py:103` is the transport write itself; the only other `print()` is `scripts/check_models.py`, a dev script off the server path). No embedded-newline risk (json escapes). Server never originates JSON-RPC requests (progress notifications are not requests). stdin EOF → prompt clean exit (`run()` breaks and returns).
- [x] §7 logging: stderr handler (`main.py:445`); rotating file handler is additive owner tooling (documented in CLAUDE.md), not a violation.
- [x] §5/§6 HTTP + OAuth: N/A — stdio-only server; credentials come from the environment (§6's stdio SHOULD).
- [x] §8 timeouts: `ETZAH_TIMEOUT` (ms) / `ETZAH_CLI_TIMEOUT` wired through `manager.py:85` → per-request provider timeout (`openrouter.py:78`); configurable, bounded.
- [x] §8 cancellation: no `notifications/cancelled` handler — conformant by design: requests are processed serially on the stdin thread, so a cancellation can only be read after the current request completed, which the spec allows ignoring (unknown/already-completed). Async cancellation would be a feature, not a conformance fix.
- [x] §9 pagination: `tools/list` returns all 18 tools, no cursor; missing `nextCursor` = end (client-visible). Ruled out with count: 18 static tools — pagination is a knob with no value here; invalid-cursor −32602 is N/A (no cursors accepted).

### Gaps → fixed in PRs
- [x] §3 unknown tool / non-string tool name → today an execution error (`isError`); the standard puts them in the protocol channel (−32602). Fix: registry lookup in `handle_tool_call` before orchestrator dispatch. (fixed: PR #114)
- [x] §3 unhandled handler exceptions → today an execution error; standard: server failures are protocol errors (−32603). Controlled `ToolOutput(success=False)` (provider/model failures with actionable text) stay execution errors. (fixed: PR #114)
- [x] §2 no-param schemas: `server_info` + `list_conversations` lack the SHOULD `"additionalProperties": false`. (fixed: PR #114)
- [x] §4 / python.md: `run()` re-fds stdout/stderr line-buffered but without explicit `encoding="utf-8"`. (fixed: PR #114)
- [x] §10 versioning (headline gap): legacy-only (`SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05",)`), no `server/discover` (MUST in the modern revision), no per-request `_meta` protocolVersion handling, no −32022 with `data.supported`. Fix = dual-era: implement `server/discover` (DiscoverResult per spec 2026-07-28), per-request `_meta` version check with −32022, lazy tool discovery (modern clients never send `initialize` — today `tools/list` is empty for them), legacy `initialize` path untouched. (fixed: PR #115)
- [x] §11 testing: no real-subprocess transport test (`test_main.py`'s `subprocess` usage is systemd-creds mocking only), no era-probe test; protocol-error channel tests ride the §3 fix. (fixed: PR #115 — transport + era-probe tests; channel tests: PR #114)

### Deferred (trigger recorded)
- Input validation of incoming arguments against `inputSchema` (draft 2020-12): tools hand-validate key params and the primary client validates its own side; a `jsonschema` dependency plus per-tool error paths is its own unit. Trigger: a second MCP client on etzah, or a malformed-args bug class showing up in practice.
