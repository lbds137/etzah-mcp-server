# Carried lows (ride the next PR in the same area)

- `ModelManager._openrouter_id`'s fallthrough `return cleaned` keeps uppercase on non-GLM/Gemini/Claude vendor IDs (`~OpenAI/GPT-Sol-Latest`), so `debate._canonical` can treat one model as two; lowercase the non-preset part there (TASK-10 PR, Gemini review r2 Low 1; src/etzah/manager.py + tools/debate.py).
- `~google/gemini-4-carbon`: agy `resolve` drops the `~`, `_openrouter_id` keeps it (OpenRouter has no `~google/gemini-4-*` alias), so the fallback and `_canonical` disagree; drop `~` on pinned (non-`-latest`) Gemini IDs (TASK-10 PR, Gemini review r2 Low 2; src/etzah/manager.py).
- tests/unit/test_debate_tool.py `test_synth_independence_compares_canonical_ids` docstring says "bare" for `~google/gemini-pro-latest` (TASK-10 PR, Gemini review r2 Low 3).
- agy `resolve` passes `gemini-4-high` through (tail empty once the effort suffix is stripped) and `_strip_agy_effort_suffix` turns it into `google/gemini-4`; require a non-empty tail after the suffix (PR #73 claude-review Low 4; src/etzah/providers/cli_sub.py).
- install.sh prints the `claude mcp add` line with unquoted `$VENV_DIR`/`$MCP_DIR` — breaks if an install path contains spaces (pre-existing; council review of the etzah-product-rename branch, scripts/ area).
- docs/DEVELOPMENT.md and docs/TESTING.md say public contributors are gated by "pre-commit's checks at commit time" — that's opt-in (only after `make install-dev`); reword to "once installed by `make install-dev`" (PR #66 review Low 1, optional; docs area).
