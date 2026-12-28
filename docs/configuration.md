# Configuration

Everything here is optional except an OpenRouter key. The [README](../README.md) has the install steps.

- [API keys](#api-keys)
- [Settings](#settings)
- [Cost](#cost)
- [What is sent where](#what-is-sent-where)
- [`private_only`](#private_only)
- [Z.ai coding plan](#zai-coding-plan)
- [Local subscription CLIs](#local-subscription-clis)
- [Saved conversations](#saved-conversations)
- [Logs](#logs)

## API keys

| Name | What for |
|------|----------|
| `OPENROUTER_API_KEY` | every model, unless another route below takes the call |
| `ZAI_CODING_API_KEY` | optional: GLM models on a [Z.ai coding plan](#zai-coding-plan) |

There are three places for a key. If a key is in more than one, the first in this list wins:

1. an environment variable set before Etzah starts, for example in the `env` block of the MCP server entry
2. the encrypted store
3. the `.env` file described under [Settings](#settings), where it is plain text

### The encrypted store

On Linux with systemd 256 or newer:

```bash
# Asks for the key with input hidden, or reads it from a pipe
./scripts/set-secret.sh OPENROUTER_API_KEY
```

The keys live together in one encrypted file, `~/.claude-mcp-servers/etzah/credentials/keys.cred`, which only your user on that machine can decrypt. Running the script again for a name replaces that key and keeps the others.

To keep the file somewhere else, set `ETZAH_CREDENTIALS_DIR` in the server's environment or in `.env`. `set-secret.sh` doesn't read `.env`, so set the variable in the shell you run it from as well.

Etzah decrypts the file on its first tool call, or at start if a key is already set in the environment.

## Settings

Settings go in the `.env` beside the launcher, `~/.claude-mcp-servers/etzah/.env`, which `install.sh` creates. Etzah reads that one file and no other: a `.env` in your project, a parent folder or your home directory is ignored. If you start the server some other way, such as the `etzah-mcp-server` console script, put the settings in the `env` block of the MCP server entry instead.

Reconnect the server after a change.

| Setting | Default | What it does |
|---------|---------|--------------|
| `ETZAH_DEFAULT_MODEL` | `~openai/gpt-sol-latest` | the model used when a call names none |
| `ETZAH_TIMEOUT` | `600000` (10 minutes) | how long one model call may take, in **milliseconds** |
| `ETZAH_CLI_TIMEOUT` | same as `ETZAH_TIMEOUT` | the same for the local CLIs, in **seconds** |
| `ETZAH_CACHE_TTL` | `3600` (1 hour) | how long the list of models is kept, in **seconds** |
| `ETZAH_SESSIONS_FILE` | `~/.claude-mcp-servers/etzah/sessions.json` | where [conversations](#saved-conversations) are saved; empty keeps them in memory only |
| `ETZAH_SESSIONS_ALL_PROJECTS` | off | `1` reaches the conversations of every project folder |
| `ETZAH_CREDENTIALS_DIR` | `~/.claude-mcp-servers/etzah/credentials` | where the [encrypted keys](#the-encrypted-store) are |
| `ETZAH_DEBUG` | off | any value writes more detail to the [log](#logs) |

A time that is not a usable number (text, a negative, `inf`, or a timeout of 0) is ignored with a warning in the log, and the default applies.

The settings for the local CLIs are [in their own section](#local-subscription-clis). `ETZAH_MCP_DIR` is read by `install.sh`, not by the server: it installs to another folder, for example to try a version without touching the one you use.

### Choosing a default model

IDs that start with `~` are OpenRouter aliases for the newest model in a family, so they don't go stale. Some examples:

| Family | `ETZAH_DEFAULT_MODEL` |
|--------|-----------------------|
| OpenAI GPT (the default) | `~openai/gpt-sol-latest` |
| Moonshot Kimi | `~moonshotai/kimi-latest` |
| Z.ai GLM | `~z-ai/glm-latest` |
| DeepSeek | `~deepseek/deepseek-pro-latest` |
| Google Gemini | `google/gemini-4-carbon` |
| Google Gemma (free) | `google/gemma-4-31b-it:free` |

`recommend_model` leaves out Anthropic models on purpose: Claude Code can already run its own Claude agents, so Etzah is for the other families. Etzah refuses models from xAI (Grok).

## Cost

Etzah has no spending limit of its own. Every call that reaches OpenRouter is
billed per token to your key, so **set a credit limit on the key** in your
OpenRouter account: that limit is the only hard stop.

What one tool call can cost:

- Most tools make one model call. `debate` makes up to nine.
- A call that fails with a transient error (rate limit, a 5xx, a dropped
  connection) is tried once more. If the first attempt had already run at the
  provider when the error came, both can be billed. A call that times out, or that
  a gateway reports as timed out, is never sent again, for that reason.
- A GLM call the Z.ai plan refuses (quota, busy, outage) falls back to
  OpenRouter, which bills it. The `[Model: ...]` line names the fallback and
  its reason.
- Etzah sets no output limit (`max_tokens`), so a long answer costs what the
  model writes.
- Cancelling a call in the client stops it: Etzah closes the connection to the
  provider, or ends the local CLI, and sends nothing more. The same happens when
  the client goes away. OpenRouter or Z.ai may still bill a request that had
  already reached them. A call that is not cancelled runs to the end or to
  `ETZAH_TIMEOUT` (default 10 minutes).

The `[Model: ...]` line under each answer shows the tokens the call used when
the provider reports them, for example
`[Model: openai/gpt-6-sol · tokens 1,234 in / 567 out]`, and the `tool_call`
log line carries the same counts as `tokens_in` and `tokens_out`.
`list_models` prints each model's price per 1M tokens where OpenRouter
publishes one.

## What is sent where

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
  host that served it. To limit one call, use [`private_only`](#private_only).
- **App attribution.** Every request carries `HTTP-Referer:
  https://github.com/lbds137/etzah-mcp-server` and `X-Title: etzah-mcp-server`,
  which is how OpenRouter attributes traffic to an app. They say which program
  made the call, not who you are.
- **Nothing from `OPENAI_*` variables.** The OpenAI SDK that Etzah uses would
  send `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID` and `OPENAI_CUSTOM_HEADERS` as
  headers to whatever host it talks to. Etzah builds its clients without them.

Conversations are also written to disk on your machine (see [Saved conversations](#saved-conversations)).
The log's `tool_call` line records the tool, model, route, duration and token
counts of each call, not the prompt or the answer; an error line carries the
error text the provider returned.

## `private_only`

Every tool that asks a model takes `private_only: true`. Ask for it in words ("use etzah privately"), or put it in your project's instructions for Claude. For that call:

- only the [local CLIs](#local-subscription-clis) and a short list on OpenRouter may answer: Anthropic, OpenAI's non-open-weight models, Gemini on Vertex, Mistral, and the GLM models that Mistral hosts
- the request is pinned to that one host, with `allow_fallbacks: false` and `data_collection: deny`
- the Z.ai plan is not used
- any other model is refused before anything is sent

A conversation that was ever private stays private. It is still [saved on your machine](#saved-conversations) as plain text.

## Z.ai coding plan

With `ZAI_CODING_API_KEY` set, requests for GLM models the plan carries (`~z-ai/glm-latest`, `z-ai/glm-5.3`, or a bare `glm-5.3`) go to the plan, which has a flat price. The answer names the route, for example `[Model: z-ai/glm-5.3 · Z.ai plan]`.

If the plan fails (quota, busy, outage), Etzah tries once through OpenRouter, which bills the call, and says so in the same place. A plan call that times out is reported as an error and is not sent on.

## Local subscription CLIs

If you have the `agy` (Google Antigravity) or `claude` program installed and signed in, Etzah can send Gemini or Claude requests through it, on your own subscription. Both are off by default.

| Gemini through `agy` | Claude through `claude` | What it does |
|---|---|---|
| `ETZAH_AGY_CLI=1` | `ETZAH_CLAUDE_CLI=1` | turns the route on |
| `ETZAH_AGY_BIN` | `ETZAH_CLAUDE_BIN` | the program to run, if it isn't on the `PATH` |
| `ETZAH_AGY_MODEL_MAP` | `ETZAH_CLAUDE_MODEL_MAP` | your own names for models: `alias=target` pairs separated by commas, or a JSON object |
| `ETZAH_AGY_QUOTA_CMD` | `ETZAH_CLAUDE_QUOTA_CMD` | a command to run before each call; if it exits with an error, the route is skipped |
| `ETZAH_AGY_PRO_MODEL`, `ETZAH_AGY_FLASH_MODEL` | | the models used for `gemini-pro-latest` (default `gemini-4-carbon-high`) and `gemini-flash-latest` (default `gemini-4-hydrogen-high`) |

`ETZAH_QUOTA_CMD` is used for both routes when a route has no quota command of its own.

## Saved conversations

Conversations are saved in `~/.claude-mcp-servers/etzah/sessions.json`, so they survive a reconnect or a restart. The file is plain text that only your user can read (mode `0600`), and it includes `private_only` conversations. Set `ETZAH_SESSIONS_FILE=""` to keep conversations in memory only.

- **Each belongs to a project.** A conversation records the folder it was started in, and the tools reach only the conversations of their own folder. `ETZAH_SESSIONS_ALL_PROJECTS=1` reaches all of them. Conversations saved by a version that didn't record the folder are reachable from everywhere.
- **The file holds 20 conversations** across all folders. Starting one more removes the one that has been idle longest, whichever folder it belongs to. Nothing expires by age.
- When a reply could not be saved, its `[Model: ...]` line says `reply not saved`.

## Logs

Both logs are in `~/.claude-mcp-servers/etzah/logs/`, readable only by you.

| File | What it holds |
|------|---------------|
| `etzah-mcp-server.log` | everything the server reports. All running servers share it, and it starts a new file at 10 MB, so older lines can be lost |
| `tool-calls.log` | one `tool_call {...}` JSON line for each call: `tool`, `model`, `route`, `duration_ms`, `result` and, when known, the token counts. At 10 MB it becomes `tool-calls.log.1`, replacing the one before, so the newest calls are always kept |
