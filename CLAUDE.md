# CLAUDE.md - Etzah MCP Server

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@~/.claude/CLAUDE.md

## Project Overview

**Etzah** is a Model Context Protocol (MCP) server that enables Claude to collaborate with multiple AI models via OpenRouter. It provides a provider-agnostic way for AI-to-AI collaboration on complex tasks, with access to GPT, Gemini, DeepSeek, Kimi, GLM, Qwen and many other models.

### Key Features
- **Multi-Model Support**: Hundreds of models via OpenRouter, plus GLM on the Z.ai coding plan
- **Dynamic Model Discovery**: List available models with their prices, filtered by provider, capability, or free tier
- **Per-Request Model Override**: Use different models for different tasks
- **Multiple Collaboration Tools**: Code review, debugging, refactoring, brainstorming, test generation, explanations, multi-turn conversations
- **Response Caching**: Tools whose answer depends only on their input opt in (`is_cacheable`); the key includes the model

## Available MCP Tools

Since this MCP server is already running, you can use these tools directly:

### Core Tools
- `mcp__etzah__ask` - Ask any model general questions
- `mcp__etzah__code_review` - Get code review
- `mcp__etzah__brainstorm` - Brainstorm ideas with AI
- `mcp__etzah__test_cases` - Generate test cases
- `mcp__etzah__explain` - Get explanations
- `mcp__etzah__synthesize_perspectives` - Combine multiple viewpoints
- `mcp__etzah__debate` - 2-4 models debate a topic (openings, rebuttals, synthesis; optional `criteria` for a scored decision table); calls run in parallel, one per debater per round
- `mcp__etzah__debug` - Diagnose an error (with `session_id`, inherits the session's model and `private_only` state unless `model` overrides it)
- `mcp__etzah__refactor` - Suggest refactorings

All 11 LLM-calling tools (`ask`, `code_review`, `debug`, `refactor`, `explain`, `brainstorm`, `test_cases`, `synthesize_perspectives`, `debate`, `start_conversation`, `continue_conversation`) accept `private_only: true` to restrict execution to local subscription CLIs (`claude`, `agy`) and the 5-vendor OpenRouter allowlist (`anthropic`, `openai` non-oss, `google` Gemini on Vertex, `mistralai`, and Mistral-hosted `z-ai/glm-5.4`, `glm-5.3`, `glm-5.3-flash`, `glm-latest`, `glm-flash-latest`) with `allow_fallbacks=false` and `data_collection=deny`.

### Conversations
- `mcp__etzah__start_conversation` / `continue_conversation` - Multi-turn conversation with a model (sessions persist across reconnects in `~/.claude-mcp-servers/etzah/sessions.json`, mode `0o600` plaintext; set `ETZAH_SESSIONS_FILE=""` to disable; each belongs to the project folder it was started in)
- `mcp__etzah__get_conversation_history` / `list_conversations` / `end_conversation`

### Model Management
- `mcp__etzah__server_info` - Check server status and current model
- `mcp__etzah__list_models` - List available models with filtering
- `mcp__etzah__set_model` - Change the active model
- `mcp__etzah__recommend_model` - Suggest models for a task

### Using Model Override

Tools that give one model's answer, such as `ask` and `code_review`, take an optional `model` parameter:

```python
# Use a specific model for a code review
mcp__etzah__code_review(
    code="def hello(): print('world')",
    focus="security",
    model="~moonshotai/kimi-latest",  # Override default model
)

# Ask a specific model
mcp__etzah__ask(question="Explain quantum computing", model="~z-ai/glm-latest")
```

## Development Workflow

### 1. Making Changes
1. Edit files in `src/etzah/`
2. Add tests in `tests/`
3. Test locally: `make test` (runs `.venv/bin/python -m pytest tests/`)

The tracking surface is the backlog.md store (`backlog/`): found work is filed
with `pnpm backlog task create` (run `pnpm install` once for the CLI) and
dispositions recorded per the `seyag:backlog-md` skill, opted in via the
`SYG_TRACKING_SURFACE=backlog-md` env pin in `.claude/settings.json`
(ec1f0e5, 2026-11-19).
`docs/IMPROVEMENT_IDEAS.md` is a pointer for visitors; its history is in git.

### 2. Deploying Changes
```bash
# Install or update: pip-installs the checked-out commit (from git) into
# ~/.claude-mcp-servers/etzah/.venv and records it in INSTALLED there
./scripts/install.sh
```
Only committed code ships: the script warns about uncommitted changes and leaves them
out, so commit (and normally merge) first. The install is a snapshot, not editable, so the
running server doesn't follow branch switches. Roll back by checking out the earlier
commit and running the script again; `~/.claude-mcp-servers/etzah/INSTALLED` records the
live sha and time.

### 3. Testing Changes
1. After deploying, reconnect etzah in each open session (`/mcp` → etzah → Reconnect)
2. Test with: `mcp__etzah__server_info`
3. Verify the server is running and models are available
4. Test each tool to ensure functionality

### 4. Shipping Changes
The owner doesn't read diffs; the pre-push hook and CI are the gates.
- **Every change lands by PR**, except the backlog-only commit in the next bullet: branch → push → PR. Open it as the owner and not as a draft, because `automerge` only fires for those. The installed pre-push hook is push-gate — it checks the cloud-suite green stamp (the green-trees TSV) for the exact pushed tree; ruff, mypy and pytest run in the cloud suite (`.claude/cloud/step0.md` + `setup.sh` + `suite.md`) and in CI. The `claude-review` job reviews the PR, and `automerge` rebase-merges it once the review passes and `test (3.12)` and `test (3.13)` are green. Never merge by hand (`gh pr merge`): a hand merge skips the review gate, and GitHub does not refuse it for an admin identity, so sessions keep this rule themselves. The one exception is a PR that changes `.github/workflows/claude-code-review.yml`. The action skips its own review there, so the owner reads it and merges it by hand. (Owner ruling 2026-10-27.)
- A commit touching only `backlog/` may go straight to `main` (owner ruling 2026-11-19; opened here 2026-12-19). The lane is declared in `.github/change-class.toml`, and `backlog-lint` must pass first: it is the Seyag plugin's store lint, not a file in this repo; without it, open a PR instead. Seyag's global pre-push hook runs first (the lint and the direct-push check), then chains to push-gate.
- `main` carries two GitHub rulesets (split 2026-12-19); a change to the rules applies both files, since `main.json` alone no longer carries the history rules. "Protect main: history" (`.github/rulesets/main-history.json`) blocks force-pushes, deletion and merge commits and has no bypass, so it applies to everyone. "Protect main" (`.github/rulesets/main.json`) requires the PR and those checks and has one bypass, the repository admin role, added for the backlog-only commit. A bypass cannot be limited to a path, so GitHub lets an admin identity skip the PR and the checks on any push or merge. What refuses other direct pushes to `main` is Seyag's pre-push hook, on this machine only.
- Code changes over ~5 lines go through delegation (§ 5); docs and CLAUDE.md edits stay inline
  with the driver (owner's ruling 2026-09-25). Delegated units always get the fresh-context
  review. Delegation decides who writes the diff, and every non-backlog diff ships by PR as above.

### 5. Delegation
This repo has adopted the harness `delegation` skill: the driver grounds and specs each unit,
a `harness:implementer` executes it in a worktree under `.claude/worktrees/` (gitignored), the
driver reads the full diff, runs a fresh-context review agent, transfers the patch with the
skill's block, then runs the gates from the main checkout and ships per § 4. Specs live in
`.claude/dispatch/` (gitignored). The skill's own text is the procedure; this section only
fills its project slots.
- **Worktree base.** `.claude/settings.json` sets `worktree.baseRef` to `head`, so the agent
  tree is cut from the main checkout's HEAD at spawn time: park the main checkout on the unit's
  branch at the spec's SHA before the Agent call. A driver session that is itself
  worktree-isolated (a background job) cannot reach a second worktree: there the worker edits
  the driver's tree directly, dispatched without the isolation flag, and the transfer step is
  skipped.
- **Step 0 for a bare worktree:** `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`.
  The Makefile falls back to the system `python` when there is no `.venv`, and it has no ruff,
  so without this the first gate fails for reasons unrelated to the diff. The dev extras are
  declared in `setup.py`, not `pyproject.toml`. Step 0 builds on the system Python 3.14; 3.12 and
  3.13 compatibility are checked only by CI (3.14 is not in the CI matrix).
- **The step-0 self-heal block in the delegation skill is the one sanctioned `git reset --hard`
  in this repo.**
- **Gate** (what the commit hook, the cloud suite and CI run; copy into every spec, run one
  at a time): `make lint`, `.venv/bin/python -m ruff format --check src/ tests/ scripts/` (the
  check form; `make format` rewrites files), `make type-check`, `make test` (about 600 tests,
  about 10 s, no key or TPM needed: provider calls are patched), `make pre-commit` (the
  installed commit hook's checks over every file: trailing whitespace, final newline,
  yaml/json/toml syntax, ruff; its ruff-format hook rewrites rather than checks, so run it
  after the check form; its cached hook environments live under `~/.cache/pre-commit`).
- **Ceilings:** ruff `line-length = 100`, rules E/F/W/I/B/UP, `tests/**` exempt from E501;
  mypy checks `src/` only, with `warn_unused_ignores`, so a stale `# type: ignore` fails it.
  No file or function length caps, no coverage threshold.
- **Landmines:** tool discovery (`src/etzah/core/registry.py`) imports every `tools/*.py`
  file except `base.py` and `_`-prefixed ones, and registers each concrete `MCPTool` subclass
  defined there, so a second concrete subclass in a tool file (a shared base that implements
  every abstract member, a copy left behind) becomes a live tool; plain helper classes are
  fine. `is_cacheable` must stay False for any tool that reads or changes server state.
- **Local-only list** (the driver keeps these; never in a spec): the TPM-sealed keys under
  `~/.claude-mcp-servers/etzah/credentials`, the installed server and `scripts/install.sh`
  (an install is machine-wide), and anything that calls OpenRouter or Z.ai live (the
  `mcp__etzah__*` tools, `make check-models`).
- **Adopted:** cloud units — the cloud suite (`.claude/cloud/step0.md`, `setup.sh` and
  `suite.md`) runs the checks (ruff, mypy, pytest); `cloud-test record RUN` records a green
  run's exact tree, and the installed push-gate hook admits only trees with a recorded
  stamp. Not adopted: the
  `dispatch-posture-gate` hook (`HARNESS_DISPATCH_SRC_RE` unset; enable it if inline
  edits keep slipping past the ~5-line rule).

## Code Architecture

### Directory Structure
```
src/etzah/
├── main.py              # EtzahMCPServer (entry point)
├── manager.py           # ModelManager: routes GLM to the Z.ai plan, the rest to OpenRouter
├── credentials.py       # Decrypts systemd user credentials into the environment
├── json_rpc.py          # JSON-RPC 2.0 over stdio: a reader, and one worker that runs requests in order
├── cancellation.py      # Ends a model call when its request is cancelled
├── providers/
│   ├── base.py          # LLMProvider interface and error classes
│   ├── cli_sub.py       # Optional local subscription CLIs (Antigravity CLI, Claude CLI)
│   ├── openrouter.py    # OpenRouter implementation
│   └── zai.py           # Z.ai coding-plan implementation
├── discovery/
│   ├── model_registry.py  # Curated models and task recommendations
│   ├── model_cache.py   # TTL-based model caching
│   └── model_filter.py  # Filter by provider, capability, etc.
├── tools/
│   ├── base.py          # MCPTool base class, ToolOutput
│   ├── ask.py, code_review.py, brainstorm.py, test_cases.py, explain.py,
│   ├── synthesize.py, debug.py, refactor.py   # Answer tools (cacheable)
│   ├── debate.py        # Multi-model debate
│   ├── conversation.py  # Multi-turn conversation tools
│   ├── list_models.py, set_model.py, recommend_model.py, server_info.py
├── core/
│   ├── registry.py      # Tool discovery (concrete MCPTool subclasses)
│   ├── orchestrator.py  # Tool execution, response cache, execution counts
│   └── observability.py # Structured single-line tool_call JSON logging
└── services/
    ├── cache.py         # Response cache (LRU + TTL)
    └── session_manager.py  # Conversation sessions
```

### Core Components

1. **ModelManager** (`src/etzah/manager.py`)
   - Routes GLM requests the Z.ai plan carries to the plan (one OpenRouter retry on failure), everything else to OpenRouter
   - Manages active model selection
   - Handles model override per-request

2. **OpenRouterProvider** (`src/etzah/providers/openrouter.py`)
   - OpenAI-compatible API client
   - Model listing and discovery
   - Error handling and retries

3. **EtzahMCPServer** (`src/etzah/main.py`)
   - Implements MCP protocol
   - Routes tool calls to appropriate handlers
   - Manages server lifecycle

### Adding New Tools

Create a new file in `src/etzah/tools/`:

```python
from .base import MCPTool, ToolOutput, get_model_manager


class MyNewTool(MCPTool):
    @property
    def name(self) -> str:
        return "my_new_tool"

    @property
    def description(self) -> str:
        return "Description of what this tool does"

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "param1": {"type": "string", "description": "..."},
                "model": {"type": "string", "description": "Optional model override"},
            },
            "required": ["param1"],
        }

    async def execute(self, parameters: dict) -> ToolOutput:
        model_manager = get_model_manager()
        if not model_manager:
            return ToolOutput(success=False, error="Model manager not available")

        # Generate content
        prompt = f"Your prompt: {parameters['param1']}"
        model_override = parameters.get("model")
        response, model_used = model_manager.generate_content(prompt, model=model_override)

        return ToolOutput(success=True, result=response)
```

Then export it in `src/etzah/tools/__init__.py` for the package API; discovery
(`src/etzah/core/registry.py`) finds it by file, not by that export.

If the tool's answer depends only on its input and the model, override `is_cacheable(parameters)` to return True so repeated calls are served from cache. Never do this for a tool that reads or changes server state.

A tool that makes several model calls can call `report_progress(done, total, message)` (from `.base`) after each one; the client then shows how far it has got. It does nothing when the client didn't ask for progress.

## Configuration

### API Keys
Keys are stored as encrypted systemd user credentials, not in `.env`:
`scripts/set-secret.sh NAME` adds or replaces NAME in `~/.claude-mcp-servers/etzah/credentials/keys.cred`
(one credential holding every key as NAME=value lines; host key + TPM2, not bound to firmware
state), and `src/etzah/credentials.py` decrypts it lazily — on the server's first tool call, or at initialize when a key is already set in the environment. One file means one TPM decrypt
(about 3 s; the TPM serializes them, so separate files would cost 3 s each). Older per-key
`NAME.cred` files still load for names keys.cred lacks, and cost nothing otherwise. An environment variable set before startup beats a credential; a credential
beats a `.env` line.
Never print a key. Pipe it straight into `set-secret.sh` instead.
- `OPENROUTER_API_KEY` (required)
- `ZAI_CODING_API_KEY` (optional): GLM models the Z.ai coding plan carries are routed
  there (`src/etzah/providers/zai.py`), with one OpenRouter retry on failure. On this
  Deck it is etzah's own key, stored by hand into the keys store (Lila, 2026-10-23;
  etzah no longer borrows Tzurot's Railway key):
  `printf %s "$ZAI_CODING_API_KEY" | ~/Projects/etzah-mcp-server/scripts/set-secret.sh ZAI_CODING_API_KEY`
  (the key is never printed and never read out of Railway; rotate it there on a breach).

### Environment Variables
```bash
# Optional
ETZAH_DEFAULT_MODEL=~openai/gpt-sol-latest       # Default model
ETZAH_CACHE_TTL=3600                              # Model cache TTL (1 hour)
ETZAH_TIMEOUT=600000                              # Request timeout (10 min, in ms)
ETZAH_CLI_TIMEOUT=600                             # CLI provider timeout in seconds (defaults to ETZAH_TIMEOUT=600s; CLI timeouts fail directly without OpenRouter fallback)
ETZAH_DEBUG=1                                     # Enable debug logging
ETZAH_SESSIONS_FILE=~/.claude-mcp-servers/etzah/sessions.json  # Conversation persistence file (mode 0600 plaintext, incl. private_only; set empty to disable)
ETZAH_SESSIONS_ALL_PROJECTS=1                     # Reach the conversations of every project folder (default: only those of the server's working directory, plus old ones without a folder)
ETZAH_AGY_CLI=1                                   # Route agy-native Gemini IDs (gemini-4-* (unsuffixed gets -high), gemini-{pro,flash}{,-latest}) via local agy first; set ETZAH_AGY_MODEL_MAP to map other Gemini IDs (e.g. google/gemini-2.5-flash)
ETZAH_CLAUDE_CLI=1                                # Route explicit Anthropic models via isolated claude -p first (set ETZAH_CLAUDE_MODEL_MAP for custom aliases)
```

### Model Selection
1. Default model: `~openai/gpt-sol-latest` (a `~` ID is an OpenRouter alias for a family's newest model)
2. Can be changed with `set_model` tool
3. Can be overridden per-request with `model` parameter
4. Recommendations (`recommend_model`, the `server_info` guide) come from
   `src/etzah/discovery/model_registry.py`. It leaves out Anthropic models on purpose:
   Claude Code can spawn its own Claude agents, so etzah is for other families.
   `make check-models` lists registry IDs that OpenRouter has dropped.
   When refreshing the registry, rank OpenAI, Google, DeepSeek, Kimi, GLM, Qwen, MiniMax and Mistral, and give the Chinese open-weight families (GLM, Kimi, Qwen, DeepSeek, MiniMax) full entries, not free-tier footnotes: the owner leans on them across her projects. Never propose a Claude default; `test_no_anthropic_models` enforces the exclusion, and an explicit `model="~anthropic/..."` override still works. Never add xAI/Grok anywhere (registry, recommendations, docs): the owner's ethical line, not reopened by benchmarks; `test_no_xai_models` guards the curated model IDs (registry, recommendations, free tier), and docs rely on review. Prefer OpenRouter's floating `~vendor/family-latest` aliases so entries don't go stale. Gemini is the exception: the owner's ruling (2026-12-06) is Gemini 4 only, and the Pro/Flash aliases don't name a generation, so Gemini entries use the pinned `google/gemini-4-*` IDs; `test_google_models_are_gemini_4` enforces it. The default stays `~openai/gpt-sol-latest` by the owner's choice; GLM on the Z.ai plan is close to free (her plan use peaks around 60% a week).

## Testing Guidelines

### Running Tests
```bash
# Run all tests
.venv/bin/python -m pytest tests/ -v

# Run with coverage
.venv/bin/python -m pytest tests/ --cov=etzah --cov-report=term-missing

# Run specific test file
.venv/bin/python -m pytest tests/unit/test_etzah/test_manager.py -v
```

### Test Structure
- `tests/unit/test_etzah/` - Unit tests for new Etzah components
- `tests/unit/` - Unit tests for shared components
- `tests/integration/` - Integration tests
- No test reaches the network: `tests/conftest.py` refuses name lookups and connections to anything but this machine, so a stub that misses fails with "a test tried to reach the network" instead of calling a provider. The OpenAI SDK brings its own HTTP client (`httpx2`), so patching `httpx.Client` does not intercept it; read headers off the client, or patch `OpenAI` itself.

## Debugging Tips

### Check Server Status
```bash
# From Claude
mcp__etzah__server_info

# Check logs (each tool call emits one `tool_call {...}` JSON line on `etzah.core.observability`
# with `tool`, `model`, `route`, `duration_ms`, `result`, plus optional `fallback`/`private_only`/`error_type`/`calls`;
# degraded lines (fields coerced via the repr fallback) add `"serialization": "repr"`,
# failed multi-call tools log `"multiple"` for `error_type` when distinct error types occurred,
# while successful calls omit top-level `error_type` — inspect `calls[]` for per-call errors)
tail -f ~/.claude-mcp-servers/etzah/logs/etzah-mcp-server.log

# The tool_call lines alone (every running server rotates the main log at 10 MB, so its older
# lines can be lost); at 10 MB this one becomes tool-calls.log.1, replacing the one before.
# Both files are mode 0600 in a 0700 folder
tail -f ~/.claude-mcp-servers/etzah/logs/tool-calls.log
```

### Common Issues
1. **"No API Key"** - Store it: `scripts/set-secret.sh OPENROUTER_API_KEY`, then reconnect
2. **Model not available** - Check model ID with list_models
3. **Timeout errors** - Increase ETZAH_TIMEOUT
4. **Rate limits** - OpenRouter has per-model rate limits
5. **Etzah serves no keys** - Check `$XDG_RUNTIME_DIR/etzah/tpm-stalled`. Keys decrypt on the first tool call (at initialize instead when a key is already set in the environment), taking turns through the lock `$XDG_RUNTIME_DIR/etzah/decrypt.lock` (15 s wait). A timed-out decrypt writes `tpm-stalled`, and decrypts then skip the TPM for 5 minutes; a reboot clears it. The server retries the decrypt on its next tool call (at most every 30 s, `KEY_RETRY_COOLDOWN_SECONDS` in `main.py`), so it recovers without a reconnect once the TPM is free. Cause seen 2026-09-24: parallel headless `claude -p` workers each started etzah and wedged the TPM queue (16+ D-state kworkers). Headless `claude -p` calls must pass `--strict-mcp-config` so they load no MCP servers.
6. **Stale server in a long-lived session** - If `server_info` shows a default model other than `ETZAH_DEFAULT_MODEL` in the installed `.env` (e.g. `anthropic/claude-opus-4.6`), the process predates the current install. Its GLM calls then go through billed OpenRouter (the `[Model: …]` label lacks `· Z.ai plan`). Pass `model:` explicitly, or reconnect (`/mcp` → etzah → Reconnect).
7. **Old server process after a reconnect** - Claude Code keeps the replaced server process alive, idle, until the session exits. Stopping it by PID with `kill -TERM <pid>` is safe; etzah keeps working (tested 2026-09-23). List first and kill by PID, never by pattern.
8. **Context windows** - OpenRouter's headline `context_length` is the largest window ANY provider serves (GLM-5.3 shows 1.31M because of Cloudflare; Z.ai and most hosts serve 1M). Read real per-provider windows from `/api/v1/models/<id>/endpoints`. Registry `context_window` is the median across providers.

## Quick Command Reference

```bash
# Development
./scripts/install.sh         # Deploy to MCP location
make test                    # Run tests (repo .venv)
make check-models            # Find registry model IDs OpenRouter dropped

# Testing MCP Tools (from Claude)
mcp__etzah__server_info          # Check status
mcp__etzah__ask                  # General query
mcp__etzah__code_review          # Review code
mcp__etzah__brainstorm           # Generate ideas
mcp__etzah__test_cases           # Create tests
mcp__etzah__explain              # Get explanation
mcp__etzah__list_models          # List available models
mcp__etzah__set_model            # Change active model

# Configuration
scripts/set-secret.sh OPENROUTER_API_KEY   # Store the key (encrypted)
vim ~/.claude-mcp-servers/etzah/.env     # Optional settings (default model, TTL, timeout)
```

## Version History

- **v5.0.0**: MCP registration key and credential store renamed; versioning restored
- **v4.0.0**: Etzah - Multi-model support via OpenRouter
- **v3.0.0**: Modular architecture with bundler
- **v2.0.0**: Dual-model support with fallback
- **v1.0.0**: Initial Gemini integration

## Important Notes

1. **Multi-model collaboration** - Use different models for different tasks
2. **Model override** - Tools that give one model's answer take an optional `model` parameter
3. **OpenRouter pricing** - Some models are free, others are paid
4. **Updates require a reconnect** - Run `scripts/install.sh`, then `/mcp` → etzah → Reconnect

Remember: Etzah enhances Claude's capabilities through collaboration with any AI model. Use the right model for each task!
