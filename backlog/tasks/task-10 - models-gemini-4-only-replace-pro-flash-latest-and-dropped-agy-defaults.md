---
id: TASK-10
title: >-
  models: Gemini 4 only (replace ~google/gemini-pro/flash-latest and the dropped
  agy defaults)
status: Done
assignee: []
created_date: '2026-12-06T13:00:00Z'
updated_date: '2026-12-06T14:04:00Z'
labels:
  - models
dependencies: []
priority: medium
ordinal: 10000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Lila 2026-12-06 (to the Deck Platform session): Gemini should only use Gemini 4 models. Deck Platform moved its `or-gemini` / `or-gemini-vertex` presets the same day (branch `worktree-gemini4-presets`, commit bd71b886) to a cost-based tiering: Hydrogen ($1.50/$7.50 per 1M, "high-efficiency workhorse") = cheap tier, Neon ($3/$15, "fast, mid-priced, coding and agentic") = standard, Carbon ($4/$20, "frontier, complex reasoning"; edges Neon on long-context and agent evals) = deep. Argon (older flagship, Carbon's price, behind on most evals) is out. Prices and positioning from OpenRouter's /api/v1/models read 12-06.

Stale spots found in this repo (code read 12-06, `7d04fe5`):
- `src/etzah/providers/cli_sub.py:442-443`: agy defaults `gemini-4-argon-high` and `gemini-3.8-flash-high`. agy dropped both (deck-platform `lanes/models.toml`: Neon replaces argon-high, Hydrogen replaces 3.8-flash-high). The live install sets no `ETZAH_AGY_CLI`, so this path is off today, but it breaks the moment it's switched on. Suggested: pro → `gemini-4-carbon-high` (or neon-high), flash → `gemini-4-hydrogen-high`; the same in `.env.example:19-20`.
- `src/etzah/discovery/model_registry.py:119,134` and the rankings at ~292-321, `src/etzah/tools/debate.py:26,31` (default and private panels), `src/etzah/manager.py:502-505`: `~google/gemini-pro-latest` / `~google/gemini-flash-latest`. These aliases follow Google's "Pro"/"Flash" families, not Gemini 4 by name; the registry comment says pro-latest = gemini-3.1-pro-preview, while OpenRouter prices the alias at $4/$20 (Gemini 4 pricing). Which model it resolves to now is unverified. Suggested: pinned `google/gemini-4-carbon` / `google/gemini-4-neon` / `google/gemini-4-hydrogen` (Vertex pinning for private mode still applies; all three are served by Google Vertex and AI Studio on OpenRouter, checked 12-06).
- Docs that echo these ids: deck-platform `agy/skills/convene-council/SKILL.md` (Deck Platform will update it once this lands).
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Shipped on branch task10-gemini4 (024b932 + 610953b review fixes + 6306765 carried lows): pinned google/gemini-4-{carbon,neon,hydrogen}; alias + agy mapping; guard test test_google_models_are_gemini_4. Cross-family review r1 BLOCK (7 fixed), r2 PASS (3 lows carried).
<!-- SECTION:NOTES:END -->
