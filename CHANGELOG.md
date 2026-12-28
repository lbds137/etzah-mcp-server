# Changelog

All notable changes to the Etzah MCP Server will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Structured single-line observability logging: every MCP tool call emits one `tool_call {...}` JSON line on `etzah.core.observability` with `tool`, resolved `model`, `route` (`zai-plan`, `agy-cli`, `claude-cli`, `openrouter`, `->openrouter` / `->privacy-gate` fallbacks, `zai-unavailable->openrouter`, `cache`, gates, `none`, or `multiple` with per-call `calls` for multi-call tools like `debate`), `duration_ms`, and `result` (never logging prompts, responses, or keys).
- Conversation sessions persist across reconnects and server restarts in `~/.claude-mcp-servers/etzah/sessions.json` (atomic `0600` writes with multi-process file locking; configurable via `ETZAH_SESSIONS_FILE`, set empty to disable; corrupt/unsupported files are backed up before the first overwrite).

- The `[Model: ...]` line under an answer shows the tokens the call used when the provider reports them (`· tokens 1,234 in / 567 out`), and the `tool_call` log line carries `tokens_in` / `tokens_out` (per call inside `calls` for multi-call tools). `docs/configuration.md` has a Cost section; it advises a credit limit on the OpenRouter key.
- `tool-calls.log`, beside the main log: the `tool_call` lines alone, so the record of routes and fallbacks is not pushed out by start-up lines. At 10 MB it becomes `tool-calls.log.1`, replacing the one before, so the newest calls are always kept, also when several servers write to it.
- A call in flight stops when the client cancels it (`notifications/cancelled`): the connection to OpenRouter or Z.ai is closed, or the local CLI and its child processes are ended, no retry or fallback follows, and the cancelled request gets no reply. Before, the call ran, and billed, to its end while every later request waited. A request that had already reached OpenRouter or Z.ai may still be billed; the log says so.
- `list_models` prints each model's price per 1M tokens (`$3 in / $15 out per 1M tokens`) where OpenRouter publishes one.
- `docs/configuration.md` says what is sent where: the three routes, that default OpenRouter calls carry no provider preferences, what `private_only` changes, and the app attribution headers.

### Changed
- Gemini is Gemini 4 only: the registry, the private debate panel, the bare and `~google/gemini-*-latest` alias mapping, and the agy defaults now use `google/gemini-4-carbon` / `-neon` / `-hydrogen`; unsuffixed agy Gemini 4 IDs get `-high`, and `gemini-3.8-flash` is no longer agy-native.
- **Behaviour change:** an empty reply from OpenRouter or Z.ai is an error (`empty reply from the model`) instead of an empty success. A reply cut off at the model's output limit is still returned, but its `[Model: ...]` line says `cut off at the output limit, the answer is incomplete`, the `tool_call` log line carries `"truncated":true`, and the result is not cached.
- **Behaviour change:** a Z.ai plan call that times out is an error and is no longer retried on OpenRouter, which bills per token. Other plan failures (quota, busy, outage) still fall back, and the `[Model: ...]` line names the fallback and its reason.
- **Behaviour change:** the OpenRouter client makes at most one retry, after a transient error (409, 429, 5xx, dropped connection), and never after a timeout. Before, the SDK default applied: two retries, timeouts included, so one call could wait three times `ETZAH_TIMEOUT` and be billed more than once.
- **Behaviour change:** the model exclusion policy (xAI / Grok) now also holds for names that hide the vendor and for the model that answered. IDs in OpenRouter's own namespace (`openrouter/auto` and the other `openrouter/...` routers and unattributed models) are refused before any call, in every tool, in `set_model` and in `list_models`. An alias (`~vendor/...-latest`) or a preset (`@preset/...`) still goes out, but if an excluded model served it the answer is rejected with an error that names both models; that call has already run and been billed.
- **Behaviour change:** a conversation belongs to the project folder it was started in (the server's working directory, stored as `project_dir` in the sessions file). `list_conversations`, `get_conversation_history`, `continue_conversation`, `end_conversation` and the `debug` tool's `session_id` reach only the conversations of their own folder; from another folder a session ID is "not found". Conversations saved before this change have no folder and stay reachable from everywhere. `ETZAH_SESSIONS_ALL_PROJECTS=1` lifts the limit. The cap of 20 conversations is still shared by all folders. A server still running the older code drops the folder of every conversation when it saves the file, so restart running servers after updating.
- **Behaviour change:** only the `.env` beside the launcher is read (`~/.claude-mcp-servers/etzah/.env` in an install). Before, Etzah also looked in the launcher's parent folder, in the working directory, in the package folder and, failing all of those, wherever `python-dotenv` found one by searching upward. The `.env` of whatever project the client was in could therefore set the default model, the sessions file or a quota command that the server runs. If you relied on a `.env` in one of those places (running from a checkout, or through the `etzah-mcp-server` console script, whose launcher folder is the venv's `bin`), move it beside the launcher or set the variables in the `env` block of the MCP server entry.
- `start_conversation` checks the first message and the model manager before it creates the session, so a refused start no longer removes the oldest conversation from a full store.
- `start_conversation` prints the `[Model: ...]` line under the first reply, like `continue_conversation` does: the route, a paid fallback and its reason are no longer hidden for the first message.
- A reply that could not be saved says so in its `[Model: ...]` line (`reply not saved: ...`), and `end_conversation` says when the removal could not be written to the store.
- The log folder is created with mode `0700` and the log files with `0600`, also after a rotation; a folder and a current log that an older version left world-readable are closed at the next start (rotated backups keep their mode inside the closed folder). The per-tool and per-handler registration lines moved from INFO to DEBUG: about 23 fewer lines per server start.
- The OpenRouter and Z.ai clients no longer send what the OpenAI SDK picks up from `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID`, `OPENAI_CUSTOM_HEADERS` and `OPENAI_ADMIN_KEY`. Those variables are meant for api.openai.com; before, an organization or project ID and any custom headers set in the environment went to both hosts with every request.
- **Behaviour change:** arguments are checked against the tool's schema before the tool runs: a wrong JSON type (a number for `model`, a string for `limit`, a non-string item in a list) and a number below the schema's `minimum` are refused with a message that names the argument, instead of a Python error text or a silently different result. `limit` in `get_conversation_history` and `list_models` must be at least 1: before, a negative history limit returned all but the first N turns, and `limit: 0` or `null` in `list_models` listed the whole catalogue (`null` now means the default of 20).
- **Behaviour change:** `ETZAH_TIMEOUT` and `ETZAH_CACHE_TTL` values that are not usable numbers (text, a negative, `inf`, `nan`, a timeout of 0) are ignored with a warning and the default applies. Before, a bad `ETZAH_TIMEOUT` left the server without a model manager, a bad `ETZAH_CACHE_TTL` failed every model call, and `0` or `inf` were taken as given. An empty value counts as unset.
- A JSON array (a batch) or any other message that is not a JSON object is answered with `-32600 Invalid request` instead of `-32603 Internal error`.
- Tool errors say `Error:` once (`Error: Error: ...` before).
- A model is tagged `vision` when its input modalities include images (`text+image+file->text` too), not only for the exact string `text+image->text`.
- Corrected descriptions: `debug` keeps no history of its own (it reads the last turns of a conversation passed as `session_id` and adds nothing to it); a conversation's `system_prompt` travels as `System: ...` text at the top of the prompt, not as a system-role message; `ETZAH_CREDENTIALS_DIR` does work from the launcher's `.env` (the README said it did not); `list_models` filters by provider, capability or free tier, not by price.
- Calls to OpenRouter name the app `etzah-mcp-server`, in the title and in the referer URL, like the repository. Before, both said `etzah-mcp` and the URL led nowhere. OpenRouter may list the new name as a separate app.
- An API error counts as a timeout by its text only when it has no HTTP status, a 408 or a 504. Before, any error that mentioned a timeout did, so a 400 about a `timeout` parameter was reported as one and a Z.ai error of that kind did not fall back.
- **Behaviour change:** a model call still running when the client closes the server's input is ended, and the server exits. Before, it ran to its end first. A script that pipes a model request into the server must keep the input open until the answer arrives.
- An OpenRouter 5xx that stands for a timeout (504, 524, or a text that says so) is not sent a second time: the call may have run, and been billed, already.
- A whole number sent as `5.0` is accepted for an integer argument, as JSON Schema says, and reaches the tool as `5`.
- `openai` is required as `>=3.0.0,<4`: the lowest version is one the tests have run on, and a new major version of the SDK is not picked up before it has been tried. `scripts/install.sh` creates `.env` with mode `0600`; an existing `.env` is left as it is.
- The README is shorter and starts with what leaves your machine, what calls cost, the install steps in the right order and something to try. Keys, every setting, costs, routes, `private_only`, saved conversations and logs moved to `docs/configuration.md`, which also covers settings that were undocumented (the local CLI routes, `ETZAH_CLI_TIMEOUT`, `ETZAH_DEBUG`, `ETZAH_MCP_DIR`). A test compares the tool tables and the settings with the code.
- Corrected: only tools that give one model's answer take a `model` parameter (the docs and the server's own instructions said all of them), and `install.sh` prints the registration command but does not register the server.

### Removed
- Removed the `council-keys` read-both fallback; both machines re-encrypted under `etzah-keys` on 2026-12-03.

## [5.0.0] - 2026-12-03

### Changed
- Renamed the MCP registration key and the credential store name: the server registers as `etzah` (tools `mcp__etzah__*`, the repo settings allow rule follows), and the systemd credential `council-keys` renames to `etzah-keys`. `scripts/set-secret.sh` writes under the new name; `credentials.py` tries `etzah-keys` first and keeps `council-keys` working as a fallback, so bundles not yet re-encrypted with the new script keep loading.

## [4.0.0] - 2026-12-03

### Added
- Progress notifications: when the client sends a `progressToken` (Claude Code does), a tool can call `report_progress` and the server sends `notifications/progress` during the call. `debate` reports each finished model call ("3/7 · Opening from Debater 2 (~z-ai/glm-latest) in"), so a minutes-long debate is no longer silent until it ends
- `recommend_model` honours `prefer_fast` (flash-class models rated for the task first, best rating first) and `min_context` (drops models whose window is too small and names them). Each registry entry records the window most providers serve, and each recommendation shows it; `make check-models` reports windows that have drifted
- `debate` tool: 2-4 models give opening statements (assigned stances or their own views), rebut each other, and a synthesis model weighs the result. Each round's calls run in parallel; a debater that fails is noted and sits out, and a debate missing a voice isn't cached
- GLM models the Z.ai coding plan carries are routed to the plan when `ZAI_CODING_API_KEY` is set (`~z-ai/*` aliases resolve against Z.ai's own model list), with one OpenRouter retry on failure; the output names the route
- API keys can be stored as encrypted systemd user credentials (`scripts/set-secret.sh`), decrypted on the server's first tool call, instead of plaintext in `.env`
- `scripts/check_models.py` (`make check-models`) lists registry model IDs that OpenRouter no longer serves
- Comprehensive test coverage for JSON-RPC layer (30 tests)
- Complete test suite for main.py entry point (16 tests)
- Test suite for BrainstormTool (12 tests)
- Python path setup in conftest.py for proper test imports
- python-dotenv to install_requires
- Type annotations throughout the codebase

### Changed
- Renamed the product from Council to Etzah: repository, Python distribution and module (council -> etzah), npm name, install location (~/.claude-mcp-servers/etzah), log and runtime paths, env var prefix (COUNCIL_* -> ETZAH_*), and docs. The MCP registration key and tool names are unchanged in this release.
- Credentials decrypt on the server's first tool call instead of at startup: a session that never calls a tool never touches the TPM (about 3 s of TPM time per start; ~10 starts/day with 0 tool calls/day measured 2026-11-10), and the first call pays the ~3 s decrypt instead. A key already set in the environment still decrypts at initialize so the manager sees every stored key; a `.env`-introduced key defers, and the stored credential still beats it
- Log lines carry the PID (`%(process)d`), so interleaved server starts are distinguishable
- `scripts/install.sh` installs the `etzah` package, as of the checked-out commit and straight from git, into the server venv instead of copying a generated single-file bundle; uncommitted changes don't ship; `launcher.py` just runs `etzah.main`. The deployed server is the code the tests run. The install writes the deployed commit to `INSTALLED`; roll back by reinstalling an earlier commit. The bundler (`scripts/bundler.py`), the committed `server.py`, and `requirements.txt` (a duplicate of `setup.py`'s dependencies) are gone
- `test_cases` sends code and feature descriptions with one neutral prompt instead of guessing which it got by keywords (it read "Users can classify tickets" as code)
- `debate` rejects more explicit models than positions, instead of silently leaving the extra models out; `recommend_model`'s "left out" note names only models that would otherwise have been listed
- All API keys live in one encrypted credential, `keys.cred`, so startup needs one TPM decrypt (about 3.5 s instead of about 7 s with two keys). `set-secret.sh NAME` adds or replaces one key in it; older per-key `NAME.cred` files still load for names it lacks
- Linting and formatting moved from flake8, black and isort to ruff, which also runs bugbear and pyupgrade rules; annotations use the Python 3.12 forms (`dict[...]`, `X | None`), and the two `str, Enum` classes are `StrEnum`
- Model registry refreshed to September 2026 and keyed on OpenRouter's floating `~vendor/family-latest` aliases, so new releases are picked up without edits
- Anthropic models removed from the registry and all recommendations: Claude Code can spawn its own Claude agents, so etzah covers other families. Recommendations draw on OpenAI, Google, DeepSeek, Kimi, GLM and Qwen; xAI, MiniMax and Mistral are rated for `list_models`
- Default model is now `~openai/gpt-sol-latest` (GPT-6 Sol)
- `server_info`'s quick guide is generated from the registry instead of a hand-written copy
- `recommend_model` prints full model IDs, which is what the `model` parameter accepts
- Test coverage increased from 49% to 80%, and every tool now has its own tests

### Removed
- xAI (Grok) models: the `~x-ai/grok-latest` registry entry is gone, and `test_no_xai_models` keeps xAI out of the registry, the recommendations and the free tier. The owner doesn't use Grok, on ethical grounds. An explicit `model=` override still reaches any OpenRouter model
- The Gemini-era debate protocol (it called a tool that no longer existed and nothing could reach it)
- `ConversationMemory` and its models: nothing wrote to it, so `server_info` always showed zero turns. `server_info` now reports the number of open conversations instead
- The `BaseTool` compatibility class, the `GeminiMCPServer` alias, and the unused `etzah_manager` lookups in `list_models` and `set_model`
- Stale Gemini-era files: `TEST_STATUS.md`, `TEST_COVERAGE_REPORT.md`, `test_runner.sh`, `run_tests.py`, and `docs/` pages for v3 migration, PyCharm, troubleshooting and old review suggestions

### Fixed
- `set_model` with `"model": null` crashed instead of asking for a model ID
- `synthesize_perspectives` failed with a bare `'content'` error when a perspective had no content, and labelled a perspective with an empty source `**:**`
- The response cache served stale results: every tool was cached for an hour keyed on its arguments alone, so `set_model` could report a switch that didn't happen, a question after a model switch got the old model's answer, and a repeated conversation message never reached the model. Only tools whose answer depends on their input alone are cached now, and the key names the model
- Tool discovery from source registered no tools (it looked for `BaseTool` subclasses; the tools subclass `MCPTool`). Only the bundle worked, through its own discovery
- A failed conversation reply left the unanswered message in the session, so a retry sent it twice
- OpenRouter's model list never refreshed, and a failed fetch looked like an empty catalog; it now refreshes per `ETZAH_CACHE_TTL`, and a failed first fetch is reported as an error
- OpenRouter errors are classified by HTTP status, and the SDK's "Request timed out." counts as retryable
- The orchestrator kept every tool result in memory for the life of the process; it keeps counters now
- The bundler no longer regex-rewrites the orchestrator; the bundle runs the source orchestrator as written
- Fallback default model `google/gemini-3-pro-preview` no longer exists on OpenRouter
- `list_models` provider filter missed `~` alias entries (their provider read as `~openai`)
- Responses name the model OpenRouter actually served, not the `~` alias that was requested
- Model metadata lookup no longer gives an older model a newer model's entry when its ID is a prefix of the newer key
- Release workflow built on Python 3.11, below `python_requires>=3.12`; it now uses 3.13
- All mypy type errors resolved - project now passes strict type checking
- Test import errors in CI (ModuleNotFoundError issues)
- Optional type hints in JSON-RPC classes
- ToolOutput import conflicts between models.base and tools.base
- CI dependency issues - all tests now pass in CI
- Model manager access pattern for tools in bundled mode

## [2.0.0] - 2025-06-10

### Added
- Dual-model support with automatic fallback
- DualModelManager class for handling primary and fallback models
- Configurable timeout for model responses
- Environment variable support for model configuration
- Comprehensive error handling and logging
- Model usage indicators in responses

### Changed
- Complete rewrite of server architecture
- Enhanced all tools with dual-model support
- Improved error messages and user feedback

## [1.0.0] - 2025-06-09

### Added
- Initial release of Gemini MCP Server
- Five core tools:
  - ask_gemini: General question answering
  - gemini_code_review: Code analysis and review
  - gemini_brainstorm: Collaborative brainstorming
  - gemini_test_cases: Test case generation
  - gemini_explain: Concept explanation
- server_info tool for status checking
- Basic MCP protocol implementation
- Installation and update scripts
- Environment variable configuration
- Comprehensive test suite

[Unreleased]: https://github.com/lbds137/etzah-mcp-server/compare/v5.0.0...HEAD
[5.0.0]: https://github.com/lbds137/etzah-mcp-server/compare/v4.0.0...v5.0.0
[4.0.0]: https://github.com/lbds137/etzah-mcp-server/releases/tag/v4.0.0
[2.0.0]: https://github.com/lbds137/etzah-mcp-server/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/lbds137/etzah-mcp-server/releases/tag/v1.0.0
