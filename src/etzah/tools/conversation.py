"""Tools for multi-turn conversations with AI models."""

import logging
import os
from pathlib import Path
from typing import Any

from ..cancellation import CallCancelled
from .base import (
    PRIVATE_ONLY_PROPERTY,
    MCPTool,
    ToolOutput,
    get_model_manager,
    parse_private_only,
)

logger = logging.getLogger(__name__)

DEFAULT_SESSIONS_FILE = "~/.claude-mcp-servers/etzah/sessions.json"

# Global session manager instance (initialized by server)
_session_manager = None


def _default_sessions_path() -> Path | None:
    """Resolve the session persistence file from ETZAH_SESSIONS_FILE or default."""
    raw = os.environ.get("ETZAH_SESSIONS_FILE")
    if raw is None:
        return Path(os.path.expanduser(DEFAULT_SESSIONS_FILE))
    stripped = raw.strip()
    return Path(os.path.expanduser(stripped)) if stripped else None


def _project_dir() -> str | None:
    """The folder this server works for: its working directory, as the client set it."""
    try:
        return os.path.realpath(os.getcwd())
    except OSError as e:
        logger.warning(f"No working directory ({e}); conversations are not scoped to a folder")
        return None


def _all_projects() -> bool:
    """Whether ETZAH_SESSIONS_ALL_PROJECTS lifts the per-folder limit.

    An environment switch, not a tool parameter: the person running the server
    decides it, not the agent calling the tools.
    """
    return os.environ.get("ETZAH_SESSIONS_ALL_PROJECTS", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def get_session_manager():
    """Get or create the session manager instance."""
    global _session_manager
    if _session_manager is None:
        from ..services.session_manager import SessionManager

        _session_manager = SessionManager(
            storage_path=_default_sessions_path(),
            project_dir=_project_dir(),
            all_projects=_all_projects(),
        )
    return _session_manager


def _cleanup_session(session_manager: Any, session_id: str) -> None:
    """Best-effort cleanup of a newly created session on startup error."""
    try:
        session_manager.end_session(session_id)
    except ValueError:
        pass
    except Exception as e:
        logger.warning(f"Failed to clean up session {session_id}: {e}")


class StartConversationTool(MCPTool):
    """Tool to start a new conversation session with a model."""

    @property
    def name(self) -> str:
        return "start_conversation"

    @property
    def description(self) -> str:
        return (
            "Start a new multi-turn conversation session with an AI model. "
            "Returns a session_id to use for follow-up messages."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": (
                        "The model to converse with (e.g., '~deepseek/deepseek-pro-latest', "
                        "'~z-ai/glm-latest'). Use list_models to see options."
                    ),
                },
                "system_prompt": {
                    "type": "string",
                    "description": (
                        "Optional instructions that set the model's role/context "
                        "(e.g., 'You are a Python expert specializing in async programming'). "
                        "Sent at the top of every prompt as 'System: ...' text, not as a "
                        "separate system-role message."
                    ),
                    "default": "",
                },
                "initial_message": {
                    "type": "string",
                    "description": ("Optional first message to send immediately after starting"),
                },
                "private_only": dict(PRIVATE_ONLY_PROPERTY),
            },
            "required": ["model"],
        }

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        """Start a new conversation session."""
        try:
            private_only, priv_err = parse_private_only(parameters)
            if priv_err:
                return ToolOutput(success=False, error=priv_err)

            model = parameters.get("model")
            if not model:
                return ToolOutput(success=False, error="Model is required")

            system_prompt = parameters.get("system_prompt", "")
            initial_message = parameters.get("initial_message")

            model_manager = get_model_manager()
            # Creating a session can evict the oldest one in the shared store,
            # so everything that can be refused is refused first
            if initial_message is not None:
                if not isinstance(initial_message, str) or not initial_message.strip():
                    return ToolOutput(
                        success=False, error="initial_message must be a non-empty string"
                    )
                if not model_manager:
                    return ToolOutput(success=False, error="Model manager not available")

            session_manager = get_session_manager()
            session_id = session_manager.create_session(
                model=model,
                system_prompt=system_prompt,
                private_only=private_only,
                model_manager=model_manager,
            )

            result_lines = [
                "✅ **Conversation Started**",
                "",
                f"**Session ID:** `{session_id}`",
                f"**Model:** {model}",
            ]
            if private_only:
                result_lines.append("**Privacy:** `private_only=true`")

            if system_prompt:
                result_lines.append(f"**System Prompt:** {system_prompt[:100]}...")

            if initial_message is not None:
                try:
                    response, model_used = session_manager.send_message(
                        session_id,
                        initial_message,
                        model_manager,
                        private_only=private_only,
                    )
                except Exception as e:
                    _cleanup_session(session_manager, session_id)
                    return ToolOutput(success=False, error=f"Initial message failed: {e}")
                except CallCancelled:
                    # The client gets no reply, so it never learns this session's ID
                    _cleanup_session(session_manager, session_id)
                    raise
                result_lines.extend(
                    [
                        "",
                        "---",
                        f"**You:** {initial_message}",
                        "",
                        f"**{model}:** {response}",
                        "",
                        f"[Model: {model_used}]",
                    ]
                )

            result_lines.extend(
                [
                    "",
                    f"💡 Use `continue_conversation` with session_id `{session_id}` to continue.",
                ]
            )

            return ToolOutput(success=True, result="\n".join(result_lines))

        except ValueError as e:
            return ToolOutput(success=False, error=str(e))
        except Exception as e:
            logger.error(f"Error starting conversation: {e}")
            return ToolOutput(success=False, error=f"Error: {str(e)}")


class ContinueConversationTool(MCPTool):
    """Tool to continue an existing conversation session."""

    @property
    def name(self) -> str:
        return "continue_conversation"

    @property
    def description(self) -> str:
        return (
            "Send a message in an existing conversation session. "
            "The model will have full context of previous messages."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "The session ID from start_conversation",
                },
                "message": {
                    "type": "string",
                    "description": "Your message to send",
                },
                "private_only": dict(PRIVATE_ONLY_PROPERTY),
            },
            "required": ["session_id", "message"],
        }

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        """Continue a conversation."""
        try:
            private_only, priv_err = parse_private_only(parameters)
            if priv_err:
                return ToolOutput(success=False, error=priv_err)

            session_id = parameters.get("session_id")
            message = parameters.get("message")

            if not session_id:
                return ToolOutput(success=False, error="session_id is required")
            if not message:
                return ToolOutput(success=False, error="message is required")

            session_manager = get_session_manager()
            session = session_manager.get_session(session_id)

            if not session:
                return ToolOutput(
                    success=False,
                    error=f"Session {session_id} not found. "
                    "Use list_conversations to see active sessions.",
                )

            model_manager = get_model_manager()
            if not model_manager:
                return ToolOutput(success=False, error="Model manager not available")

            response, model_used = session_manager.send_message(
                session_id,
                message,
                model_manager,
                private_only=private_only,
            )

            updated = session_manager.get_session(session_id) or session
            turn_count = len(updated.turns) // 2
            result = (
                f"**Turn {turn_count}** (Session: `{session_id}`)\n\n"
                f"**You:** {message}\n\n"
                f"**{updated.model}:** {response}\n\n"
                f"[Model: {model_used}]"
            )

            return ToolOutput(success=True, result=result)

        except ValueError as e:
            return ToolOutput(success=False, error=str(e))
        except Exception as e:
            logger.error(f"Error in conversation: {e}")
            return ToolOutput(success=False, error=f"Error: {str(e)}")


class ListConversationsTool(MCPTool):
    """Tool to list active conversation sessions."""

    @property
    def name(self) -> str:
        return "list_conversations"

    @property
    def description(self) -> str:
        return (
            "List the active conversation sessions of this project folder "
            "with their status and preview."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        """List active conversations."""
        try:
            session_manager = get_session_manager()
            sessions = session_manager.list_sessions()
            stats = session_manager.get_stats()
            elsewhere = stats["active_sessions"] - len(sessions)

            if not sessions:
                other_folders = (
                    f" ({elsewhere} in other project folders are not shown.)" if elsewhere else ""
                )
                return ToolOutput(
                    success=True,
                    result=(
                        f"📭 **No active conversations**{other_folders}\n\n"
                        "Use `start_conversation` to begin a new session."
                    ),
                )

            counts = f"{stats['active_sessions']}/{stats['max_sessions']}"
            if elsewhere:
                counts = f"{len(sessions)} in this project folder; {counts} in the shared store"

            result_lines = [
                f"📋 **Active Conversations** ({counts})",
                "",
            ]

            for s in sessions:
                result_lines.extend(
                    [
                        f"### `{s['session_id']}`",
                        f"- **Model:** {s['model']}",
                        f"- **Turns:** {s['turns']}",
                        f"- **Last Activity:** {s['last_activity']}",
                        f"- **Preview:** _{s['preview']}_...",
                        "",
                    ]
                )

            result_lines.append("💡 Use `continue_conversation` with a session_id to resume.")

            return ToolOutput(success=True, result="\n".join(result_lines))

        except Exception as e:
            logger.error(f"Error listing conversations: {e}")
            return ToolOutput(success=False, error=f"Error: {str(e)}")


class EndConversationTool(MCPTool):
    """Tool to end a conversation session."""

    @property
    def name(self) -> str:
        return "end_conversation"

    @property
    def description(self) -> str:
        return "End a conversation session. Optionally get a summary of the conversation."

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "The session ID to end",
                },
                "summarize": {
                    "type": "boolean",
                    "description": "Whether to return a summary of the conversation",
                    "default": True,
                },
            },
            "required": ["session_id"],
        }

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        """End a conversation session."""
        try:
            session_id = parameters.get("session_id")
            summarize = parameters.get("summarize", True)

            if not session_id:
                return ToolOutput(success=False, error="session_id is required")

            session_manager = get_session_manager()
            summary = session_manager.end_session(session_id, summarize=summarize)

            return ToolOutput(
                success=True,
                result=f"✅ **Conversation Ended**\n\n{summary}",
            )

        except ValueError as e:
            return ToolOutput(success=False, error=str(e))
        except Exception as e:
            logger.error(f"Error ending conversation: {e}")
            return ToolOutput(success=False, error=f"Error: {str(e)}")


class GetConversationHistoryTool(MCPTool):
    """Tool to get the history of a conversation."""

    @property
    def name(self) -> str:
        return "get_conversation_history"

    @property
    def description(self) -> str:
        return "Get the full message history of a conversation session."

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "The session ID",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Limit to last N turns (optional)",
                },
            },
            "required": ["session_id"],
        }

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        """Get conversation history."""
        try:
            session_id = parameters.get("session_id")
            limit = parameters.get("limit")

            if not session_id:
                return ToolOutput(success=False, error="session_id is required")

            session_manager = get_session_manager()
            session = session_manager.get_session(session_id)

            if not session:
                return ToolOutput(success=False, error=f"Session {session_id} not found")

            history = session_manager.get_history(session_id, limit=limit)

            result_lines = [
                f"📜 **Conversation History** (`{session_id}`)",
                f"**Model:** {session.model}",
                "",
            ]

            if session.system_prompt:
                result_lines.extend(
                    [
                        f"**System:** {session.system_prompt}",
                        "",
                        "---",
                        "",
                    ]
                )

            for turn in history:
                role = "You" if turn["role"] == "user" else session.model
                result_lines.append(f"**{role}:** {turn['content']}")
                result_lines.append("")

            return ToolOutput(success=True, result="\n".join(result_lines))

        except ValueError as e:
            return ToolOutput(success=False, error=str(e))
        except Exception as e:
            logger.error(f"Error getting history: {e}")
            return ToolOutput(success=False, error=f"Error: {str(e)}")
