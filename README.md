# Etzah MCP Server

A Model Context Protocol (MCP) server that enables Claude to collaborate with multiple AI models via OpenRouter. Access OpenAI, Google, DeepSeek, Moonshot (Kimi), Z.ai (GLM), Qwen, Mistral and many more.

## Features

- **Multi-Model Support**: Access hundreds of models via OpenRouter, plus GLM on a Z.ai coding plan
- **Dynamic Model Discovery**: List available models with their prices, filtered by provider, capability, or free tier
- **Per-Request Model Override**: Use different models for different tasks
- **Multiple Collaboration Tools**: Multi-model debates, code review, debugging, refactoring, brainstorming, test generation, explanations, multi-turn conversations
- **Response Caching**: A repeated question to the same model is answered from cache for an hour

## Quick Start

### 1. Prerequisites

- Python 3.12+
- [Claude Desktop](https://claude.ai/download) or [Claude Code](https://claude.ai/code)
- [OpenRouter API Key](https://openrouter.ai/keys)

### 2. Installation

```bash
# Clone the repository
git clone https://github.com/lbds137/etzah-mcp-server.git
cd etzah-mcp-server

# Create the dev venv and install dependencies
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

### 3. Configuration

**API keys** are best stored encrypted, so they never sit in a plaintext file.
On a Linux machine with systemd 256 or newer, run:

```bash
# Prompts for the key with input hidden, or reads it from a pipe
./scripts/set-secret.sh OPENROUTER_API_KEY

# Optional: route GLM models through a Z.ai coding plan (flat rate)
./scripts/set-secret.sh ZAI_CODING_API_KEY
```

The keys live together in one encrypted file,
`~/.claude-mcp-servers/etzah/credentials/keys.cred`, which only your user on
that machine can decrypt. Running `set-secret.sh` again for a name replaces that
key and keeps the others. Etzah decrypts the file on its first tool call (at
initialize instead when a key is already set in the environment), so a session
that never calls a tool never touches the TPM.
A key set as an environment variable before etzah starts takes priority over
a stored credential; a stored credential takes priority over a `.env` line, so
a stale `.env` can't shadow a new key. To keep the credentials somewhere else,
set `ETZAH_CREDENTIALS_DIR` in the server's environment (for example in the
MCP server entry of your Claude config) or in the `.env` described below; the
server reads both. `scripts/set-secret.sh` does not read `.env`, so set the
variable in the shell you run it from as well, or the key is stored in the
default folder.

**Other settings** go in the `.env` beside the launcher,
`~/.claude-mcp-servers/etzah/.env` (optional; defaults shown). Etzah reads that
one file and no other: a `.env` in the project you are working in, in a parent
folder or in your home directory is ignored. If you start the server some other
way (the `etzah-mcp-server` console script, for example), put the settings in
the `env` block of the MCP server entry instead.

```bash
ETZAH_DEFAULT_MODEL=~openai/gpt-sol-latest
ETZAH_CACHE_TTL=3600
ETZAH_TIMEOUT=600000
# ETZAH_SESSIONS_FILE=~/.claude-mcp-servers/etzah/sessions.json  # empty disables persistence
```

`ETZAH_TIMEOUT` is in milliseconds and `ETZAH_CACHE_TTL` in seconds. A value
that is not a usable number (text, a negative, `inf`, or a timeout of 0) is
ignored with a warning in the log, and the default applies.

With a Z.ai key set, requests for GLM models the plan carries (`~z-ai/glm-latest`,
`z-ai/glm-5.3`, or a bare `glm-5.3`) go to the plan. The output names the route,
for example `[Model: z-ai/glm-5.3 · Z.ai plan]`. If the plan fails (quota, busy,
outage), etzah retries once through OpenRouter and says so in the same place.
A plan call that times out is the exception: it is reported as an error and is
not sent on to OpenRouter.

### Cost

Etzah has no spending limit of its own. Every call that reaches OpenRouter is
billed per token to your key, so **set a credit limit on the key** in your
OpenRouter account: that limit is the only hard stop.

What one tool call can cost:

- Most tools make one model call. `debate` makes up to nine.
- A call that fails with a transient error (rate limit, a 5xx, a dropped
  connection) is tried once more. A call that times out is never sent again,
  because the first attempt may already be billed.
- A GLM call the Z.ai plan refuses (quota, busy, outage) falls back to
  OpenRouter, which bills it. The `[Model: ...]` line names the fallback and
  its reason.
- Etzah sets no output limit (`max_tokens`), so a long answer costs what the
  model writes.
- A call in flight cannot be cancelled: it runs, and bills, to the end or to
  `ETZAH_TIMEOUT` (default 10 minutes).

The `[Model: ...]` line under each answer shows the tokens the call used when
the provider reports them, for example
`[Model: openai/gpt-6-sol · tokens 1,234 in / 567 out]`, and the `tool_call`
log line carries the same counts as `tokens_in` and `tokens_out`.
`list_models` prints each model's price per 1M tokens where OpenRouter
publishes one.

### What is sent where

A tool call sends its whole prompt to a model outside your machine: the
question, any code or error text you passed, and for a conversation the system
prompt and every earlier turn. Etzah adds nothing of its own (no file contents,
no environment, no key other than the route's own). The `[Model: ...]` line
under each answer names the route that was used.

| Route | Used for | Goes to |
|-------|----------|---------|
| OpenRouter | every model, unless a route below takes it | `openrouter.ai`, which forwards the prompt to a provider that hosts the model |
| Z.ai plan | GLM models, when `ZAI_CODING_API_KEY` is set | `api.z.ai` |
| Local CLIs | Gemini with `ETZAH_AGY_CLI=1`, Claude with `ETZAH_CLAUDE_CLI=1` | the `agy` or `claude` program on your machine, which sends it to Google or Anthropic under your own login |

What to know about the OpenRouter route:

- **No provider preferences by default.** OpenRouter picks the host, and Etzah
  does not ask for `data_collection: deny`. Which hosts may see your prompts,
  and whether they may keep or train on them, is decided by the privacy
  settings of your OpenRouter account. The answer names the model, not the
  host that served it.
- **`private_only: true`** changes that for one call. Every tool that calls a
  model accepts it. The call is then limited to the local CLIs and to an
  allowlist on OpenRouter (Anthropic, OpenAI's non-open-weight models, Gemini
  on Vertex, Mistral, and the GLM models Mistral hosts), pinned to that one
  host with `allow_fallbacks: false` and `data_collection: deny`. Any other
  model is refused before anything is sent, and the Z.ai plan is not used. A
  conversation that was ever private stays private.
- **App attribution.** Every request carries `HTTP-Referer:
  https://github.com/lbds137/etzah-mcp` and `X-Title: etzah-mcp`, which is how
  OpenRouter attributes traffic to an app. They say which program made the
  call, not who you are.
- **Nothing from `OPENAI_*` variables.** The OpenAI SDK that Etzah uses would
  send `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID` and `OPENAI_CUSTOM_HEADERS` as
  headers to whatever host it talks to. Etzah builds its clients without them.

Conversations are also written to disk on your machine (see Conversations).
The log's `tool_call` line records the tool, model, route, duration and token
counts of each call, not the prompt or the answer; an error line carries the
error text the provider returned.

### 4. Register with Claude

```bash
# Install to MCP location
./scripts/install.sh

# Or manually register (use the venv's python, not the system python3)
claude mcp add etzah -s user -- ~/.claude-mcp-servers/etzah/.venv/bin/python ~/.claude-mcp-servers/etzah/launcher.py
```

## Available Tools

### Core Tools

| Tool | Description |
|------|-------------|
| `ask` | General questions and problem-solving assistance |
| `code_review` | Code review feedback (security, performance, best practices) |
| `brainstorm` | Collaborative brainstorming for architecture and design |
| `test_cases` | Generate comprehensive test scenarios |
| `explain` | Clear explanations of complex code or concepts |
| `synthesize_perspectives` | Combine multiple viewpoints into a coherent summary |
| `debate` | 2-4 models argue a topic, rebut each other, and one synthesizes (default panel: GPT, GLM, Kimi) |
| `debug` | Diagnose an error from its message, stack trace and code |
| `refactor` | Suggest refactorings toward a stated goal |

### Conversations

Sessions persist across `/mcp -> Reconnect` and server restarts in `~/.claude-mcp-servers/etzah/sessions.json` (stored as mode `0600` plaintext JSON, including `private_only` sessions; set `ETZAH_SESSIONS_FILE=""` to keep conversations in memory only).

Every Etzah server you run shares that one file, so each conversation records the project folder it was started in (the server's working directory), and the tools list, read, continue and end only the conversations of their own folder. Conversations saved before the folder was recorded have none and stay reachable from everywhere. Set `ETZAH_SESSIONS_ALL_PROJECTS=1` to reach every folder's conversations. The file holds at most 20 conversations across all folders: starting one more removes the one that has been idle longest, whichever folder it belongs to, and nothing expires by age. When a reply could not be saved, its `[Model: ...]` line says `reply not saved`.

| Tool | Description |
|------|-------------|
| `start_conversation` | Open a multi-turn conversation with a model |
| `continue_conversation` | Send the next message in a conversation |
| `get_conversation_history` | Show a conversation's turns |
| `list_conversations` | List open conversations |
| `end_conversation` | Close a conversation |

### Model Management

| Tool | Description |
|------|-------------|
| `server_info` | Check server status and current model |
| `list_models` | List available models with filtering |
| `set_model` | Change the active model for subsequent requests |
| `recommend_model` | Suggest models for a task (coding, reasoning, vision, ...) |

### Model Override

All tools support an optional `model` parameter to use a specific model:

```python
# Use Kimi for code review
mcp__etzah__code_review(
    code="def hello(): print('world')", focus="security", model="~moonshotai/kimi-latest"
)

# Use GLM for brainstorming
mcp__etzah__brainstorm(topic="API design patterns", model="~z-ai/glm-latest")
```

## Popular Model Configurations

IDs that start with `~` are OpenRouter aliases that always point at the newest
model in a family, so they don't go stale. Etzah's recommendations leave out
Anthropic models on purpose: Claude Code can already run its own Claude agents,
so etzah is for other model families.

### OpenAI GPT (Default)
```bash
ETZAH_DEFAULT_MODEL=~openai/gpt-sol-latest
```

### Moonshot Kimi
```bash
ETZAH_DEFAULT_MODEL=~moonshotai/kimi-latest
```

### Z.ai GLM
```bash
ETZAH_DEFAULT_MODEL=~z-ai/glm-latest
```

### DeepSeek
```bash
ETZAH_DEFAULT_MODEL=~deepseek/deepseek-pro-latest
```

### Google Gemini
```bash
ETZAH_DEFAULT_MODEL=google/gemini-4-carbon
```

### Google Gemma (Free)
```bash
ETZAH_DEFAULT_MODEL=google/gemma-4-31b-it:free
```

## Development

### Project Structure
```
etzah-mcp-server/
├── src/etzah/           # Main source code
│   ├── main.py           # EtzahMCPServer entry point
│   ├── manager.py        # ModelManager (routes to OpenRouter or the Z.ai plan)
│   ├── credentials.py    # Decrypts stored API keys on first use
│   ├── providers/        # OpenRouter and Z.ai coding-plan providers
│   ├── discovery/        # Model registry, filtering and caching
│   ├── tools/            # MCP tool implementations
│   ├── core/             # Tool registry and orchestrator
│   └── services/         # Response cache and conversation sessions
├── tests/                # Test suite
├── scripts/              # install.sh, set-secret.sh, check_models.py
├── launcher.py           # Entry point the installed server runs
├── CLAUDE.md            # Claude Code instructions
└── README.md            # This file
```

### Running Tests
```bash
# Uses the repo's .venv (see Installation)
make test        # or: .venv/bin/python -m pytest tests/
make test-cov    # with coverage
```

## Updating

To update your local MCP installation after making changes:

```bash
./scripts/install.sh
```

The script installs the `etzah` package, as of the commit you have checked
out, into the server's own venv (`~/.claude-mcp-servers/etzah/.venv`), next to
`launcher.py`, and writes that commit to `INSTALLED` there. It installs from git,
so uncommitted changes are left out (the script warns about them): commit first.
The install is a snapshot: switching branches in the repo doesn't change the
running server. To roll back,
check out the earlier commit and run `./scripts/install.sh` again.

Then reconnect the server in each open Claude Code session (`/mcp` → etzah →
Reconnect), or restart Claude Desktop.

## Troubleshooting

### Server not found
```bash
# Check registration
claude mcp list

# Re-register if needed
./scripts/install.sh
```

### API Key Issues
```bash
# Check the stored credentials exist (this never prints a key)
ls ~/.claude-mcp-servers/etzah/credentials/

# Store or replace a key
./scripts/set-secret.sh OPENROUTER_API_KEY
```
Then reconnect etzah and run `mcp__etzah__server_info` or
`mcp__etzah__list_models(limit=5)`. The server log is
`~/.claude-mcp-servers/etzah/logs/etzah-mcp-server.log` (each tool call writes
one structured `tool_call {...}` JSON line with `tool`, `model`, `route`,
`duration_ms`, and `result`).

The same `tool_call` lines also go to `tool-calls.log` in that folder: the
record of which route answered each call and what fell back. The main log is
shared by every running server process, each of which rotates it at 10 MB, so
its older lines can be lost; `tool-calls.log` is only ever appended to and
never rotated, so delete or trim it yourself when it grows. Both files are created readable by you alone (mode
`0600`, in a `0700` folder).

### Model Not Available
Use `list_models` to find available models:
```python
mcp__etzah__list_models(provider="moonshotai")
```

## Version History

- **v5.0.0**: MCP registration key and credential store renamed; versioning restored
- **v4.0.0**: Etzah - Multi-model support via OpenRouter
- **v3.0.0**: Modular architecture with bundler
- **v2.0.0**: Dual-model support with fallback
- **v1.0.0**: Initial Gemini integration

## AI-assisted development

Development of Etzah is AI-assisted, using several AI models from multiple providers, openly labeled as such. With one exception, every change lands by pull request after an automated AI review, the full automated test suite and CI; green checks merge it automatically. The one exception is changes to the review workflow itself, which the maintainer reviews and merges by hand. The maintainer decides product and design questions.

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built for [Claude](https://claude.ai) using the Model Context Protocol
- Powered by [OpenRouter](https://openrouter.ai/) for multi-model access
