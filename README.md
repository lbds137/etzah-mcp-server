# Etzah MCP Server

Etzah lets Claude ask other AI models for a second opinion. You stay in Claude Code or Claude Desktop, and Claude can send a question, a piece of code or a design to GPT, Gemini, GLM, Kimi, DeepSeek and others, then bring back the answer.

It has tools for asking a question, reviewing code, debugging, brainstorming, and having several models debate a topic. The [full list](#available-tools) is below.

## Before you install

- **Your text leaves your machine.** What Claude sends goes to [OpenRouter](https://openrouter.ai/) and on to a company that runs the model. Claude decides what to include, so expect code from your project. Every tool that asks a model takes a `private_only` option, which limits the companies that can receive the request. See [What is sent where](docs/configuration.md#what-is-sent-where).
- **Calls cost money.** OpenRouter bills your account for each request, and one debate can make nine. Etzah has no spending limit of its own, so set a credit limit on your OpenRouter key. See [Cost](docs/configuration.md#cost).

You need Python 3.12 or newer, git, an [OpenRouter API key](https://openrouter.ai/keys), and [Claude Code](https://claude.ai/code) or [Claude Desktop](https://claude.ai/download).

## Install

1. Get the code and install the server into `~/.claude-mcp-servers/etzah`:

   ```bash
   git clone https://github.com/lbds137/etzah-mcp-server.git
   cd etzah-mcp-server
   ./scripts/install.sh
   ```

2. Store your OpenRouter key. On Linux with systemd 256 or newer, keep it encrypted (the script asks for the key and hides what you type):

   ```bash
   ./scripts/set-secret.sh OPENROUTER_API_KEY
   ```

   On any other system, including a Mac, add this line to `~/.claude-mcp-servers/etzah/.env`. The key is then stored as plain text, in a file only you can read.

   ```
   OPENROUTER_API_KEY=your-key
   ```

3. Register the server with Claude Code:

   ```bash
   claude mcp add etzah -s user -- ~/.claude-mcp-servers/etzah/.venv/bin/python ~/.claude-mcp-servers/etzah/launcher.py
   ```

   For Claude Desktop, use the command and arguments that `install.sh` prints at the end.

## Try it

Start a new Claude Code session and ask:

> Use etzah to ask Kimi what could go wrong with storing dates as local time.

The answer ends with the name of the model that gave it. If something fails, see [Troubleshooting](#troubleshooting).

## Available Tools

### Ask and review

| Tool | Description |
|------|-------------|
| `ask` | General questions and problem-solving |
| `code_review` | Code review feedback (security, performance, best practices) |
| `brainstorm` | Ideas for architecture and design |
| `test_cases` | Test scenarios for a piece of code |
| `explain` | Explanations of complex code or concepts |
| `synthesize_perspectives` | Combine several viewpoints into one summary |
| `debate` | 2-4 models argue a topic, answer each other, and one sums up (default panel: GPT, GLM, Kimi) |
| `debug` | Diagnose an error from its message, stack trace and code |
| `refactor` | Suggest refactorings toward a stated goal |

A repeated question to the same model is answered from a cache for an hour.

### Conversations

| Tool | Description |
|------|-------------|
| `start_conversation` | Open a conversation with a model |
| `continue_conversation` | Send the next message |
| `get_conversation_history` | Show the messages so far |
| `list_conversations` | List open conversations |
| `end_conversation` | Close a conversation |

Conversations survive a restart: they are saved as plain text on your machine. See [Saved conversations](docs/configuration.md#saved-conversations).

### Models

| Tool | Description |
|------|-------------|
| `server_info` | Check the server and the current model |
| `list_models` | List available models with their prices, filtered by provider, capability or free tier |
| `set_model` | Change the default model until the server restarts |
| `recommend_model` | Suggest models for a task (coding, reasoning, vision and others) |

Tools that give one model's answer, such as `ask` and `code_review`, take an optional `model` parameter. In practice you name the model in your request ("ask GLM to review this"), and Claude fills it in.

To change the default model for good, or to use a Z.ai coding plan or the command-line tools of a Gemini or Claude subscription, see [Configuration](docs/configuration.md).

## Updating

```bash
git pull
./scripts/install.sh
```

Then reconnect the server in each open Claude Code session (`/mcp` → etzah → Reconnect), or restart Claude Desktop.

## Troubleshooting

- **Claude doesn't know etzah.** Run `claude mcp list`. If etzah is missing, repeat step 3 of [Install](#install).
- **The key is refused or missing.** Store it again (step 2 of [Install](#install)), reconnect etzah, and ask Claude to run etzah's `server_info`.
- **A model isn't available.** Ask Claude to run etzah's `list_models` for that provider.
- **Something else.** The log is `~/.claude-mcp-servers/etzah/logs/etzah-mcp-server.log`. [Logs](docs/configuration.md#logs) says what it holds.

## Development

[Development guide](docs/DEVELOPMENT.md) · [Testing guide](docs/TESTING.md) · [Changelog](CHANGELOG.md)

## AI-assisted development

Development of Etzah is AI-assisted, using several AI models from multiple providers, openly labeled as such. With one exception, every change lands by pull request after an automated AI review, the full automated test suite and CI; green checks merge it automatically. The one exception is changes to the review workflow itself, which the maintainer reviews and merges by hand. The maintainer decides product and design questions.

## License

MIT License - see [LICENSE](LICENSE) file for details.
