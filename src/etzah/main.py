"""
Main MCP server implementation that orchestrates all modular components.
"""

import logging
import os
import sys
import time
from contextlib import nullcontext
from logging.handlers import RotatingFileHandler
from os import PathLike
from typing import IO, Any

from . import __version__
from .core.observability import log_tool_call, sanitize_tool
from .core.orchestrator import ConversationOrchestrator
from .core.registry import ToolRegistry
from .credentials import load_credentials
from .json_rpc import (
    ERROR_INVALID_PARAMS,
    ERROR_UNSUPPORTED_PROTOCOL_VERSION,
    JsonRpcServer,
    create_error_response,
    create_result_response,
)
from .manager import ModelManager
from .services.cache import ResponseCache
from .tools.base import ProgressCallback, progress_reporter

# Protocol versions negotiated on the legacy `initialize` channel. The first
# entry is the default returned when a client requests an unknown version
# (spec-compliant fallback).
LEGACY_PROTOCOL_VERSIONS = ("2024-11-05",)

# The modern era: a client sends its protocol version in every request's
# `_meta` and never calls initialize. server/discover advertises these.
MODERN_PROTOCOL_VERSIONS = ("2026-07-28",)


def _bounded_echo(value: Any) -> str:
    """A bounded rendering for logs and error data: the first 128 chars of a
    string (newlines and other control characters included), else
    ``<type-name>``.

    Not escaped. Log callers must format with ``!r`` to keep the record
    one-line-safe; error-data callers are safe because the payload goes
    through JSON encoding, which escapes control characters.
    """
    return value[:128] if isinstance(value, str) else f"<{type(value).__name__}>"


# Try to import dotenv if available
try:
    from dotenv import load_dotenv

    HAS_DOTENV = True
except ImportError:
    HAS_DOTENV = False

    def load_dotenv(
        dotenv_path: str | PathLike[str] | None = None,
        stream: IO[str] | None = None,
        verbose: bool = False,
        override: bool = False,
        interpolate: bool = True,
        encoding: str | None = None,
    ) -> bool:
        """Dummy function when dotenv is not available."""
        return False


logger = logging.getLogger(__name__)

# Handlers run serially on the stdin thread, and a lock-wait failure can cost 15 s per retry.
KEY_RETRY_COOLDOWN_SECONDS = 30

# %(process)d keeps interleaved server starts distinguishable in the log
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(process)d - %(message)s"


def _tool_error(request_id: Any, message: str) -> dict[str, Any]:
    """Build a tools/call result that signals a tool-level failure.

    MCP spec: a tool failure is conveyed inside ``result`` with ``isError: true``
    and the error text as content. It is NOT a JSON-RPC error — those are
    reserved for protocol-level failures.
    """
    return create_result_response(
        request_id,
        {"content": [{"type": "text", "text": f"Error: {message}"}], "isError": True},
    )


class EtzahMCPServer:
    """Main MCP Server that integrates all modular components."""

    def __init__(self):
        """Initialize the server with modular components."""
        # Load .env values now; the credential decrypt is deferred to the first
        # tool call (it costs ~3 s on the TPM and most sessions never call one).
        # _env_file_vars records the names the .env file INTRODUCED, so the
        # later decrypt can still beat a .env-introduced value while a variable
        # set before startup keeps winning over both.
        self._env_file_vars: set[str] = set()
        self._load_env_file()

        self.model_manager: ModelManager | None = None
        self.tool_registry = ToolRegistry()
        # Discover here, not in initialize: a modern client never sends
        # initialize, and would otherwise see an empty tools/list.
        self.tool_registry.discover_tools()
        logger.info(f"Registered {len(self.tool_registry.list_tools())} tools")
        self.cache = ResponseCache(max_size=100, ttl_seconds=3600)
        self.orchestrator: ConversationOrchestrator | None = None
        self._last_key_retry: float | None = None

        # Create JSON-RPC server
        self.server = JsonRpcServer("etzah-mcp-server")
        self._setup_handlers()

        # Make server instance available globally for tools
        import etzah

        etzah._server_instance = self

    @staticmethod
    def _launcher_dir() -> str:
        """Directory of the main entry point (launcher.py in an install)."""
        return os.path.dirname(os.path.abspath(sys.argv[0]))

    def _load_credentials(self) -> None:
        """Load API keys stored as systemd user credentials."""
        directory = os.getenv("ETZAH_CREDENTIALS_DIR") or os.path.join(
            self._launcher_dir(), "credentials"
        )
        load_credentials(directory, overrides=self._env_file_vars)

    def _load_env_file(self) -> None:
        """Load .env file from multiple possible locations."""
        if not hasattr(self, "_env_file_vars"):
            # Bare instances built with object.__new__ in tests skip __init__
            self._env_file_vars = set()

        # Try multiple locations for .env file
        # 1. Directory of the main entry point (works with launcher.py)
        main_dir = self._launcher_dir()
        # 2. Parent directory of main (in case we're in a subdirectory)
        parent_dir = os.path.dirname(main_dir)
        # 3. Current working directory
        cwd = os.getcwd()
        # 4. Script directory (where this file is)
        script_dir = os.path.dirname(os.path.abspath(__file__))

        env_locations = [
            os.path.join(main_dir, ".env"),
            os.path.join(parent_dir, ".env"),
            os.path.join(cwd, ".env"),
            os.path.join(script_dir, ".env"),
        ]

        # If python-dotenv is available, try to use it first
        if HAS_DOTENV:
            env_loaded = False
            for env_path in env_locations:
                if os.path.exists(env_path):
                    logger.info(f"Loading .env from {env_path}")
                    before = set(os.environ)
                    load_dotenv(env_path)
                    self._env_file_vars.update(set(os.environ) - before)
                    env_loaded = True
                    break

            if not env_loaded:
                # Try current directory as last fallback
                logger.info("No .env file found in expected locations, trying current directory")
                before = set(os.environ)
                load_dotenv()
                self._env_file_vars.update(set(os.environ) - before)
        else:
            # Manual .env loading if python-dotenv is not available
            for env_path in env_locations:
                if os.path.exists(env_path):
                    logger.info(f"Loading .env from {env_path} (manual mode)")
                    try:
                        before = set(os.environ)
                        with open(env_path) as f:
                            for line in f:
                                line = line.strip()
                                if line and not line.startswith("#") and "=" in line:
                                    key, value = line.split("=", 1)
                                    # Strip whitespace from key and value
                                    key = key.strip()
                                    value = value.strip()
                                    # Remove quotes if present
                                    if (value.startswith('"') and value.endswith('"')) or (
                                        value.startswith("'") and value.endswith("'")
                                    ):
                                        value = value[1:-1]
                                    # Like load_dotenv: don't override a variable
                                    # that is already set (e.g. by a credential)
                                    os.environ.setdefault(key, value)
                                    if key == "OPENROUTER_API_KEY":
                                        logger.info(
                                            f"Set OPENROUTER_API_KEY from .env file "
                                            f"(length: {len(value)})"
                                        )
                        self._env_file_vars.update(set(os.environ) - before)
                        break
                    except Exception as e:
                        logger.error(f"Failed to load .env file: {e}")

    def _initialize_model_manager(self) -> bool:
        """Initialize the model manager with API key."""
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            logger.error("No OPENROUTER_API_KEY found in environment. Please check your .env file.")
            # Log all env vars starting with OPENROUTER or ETZAH for debugging
            relevant_vars = {
                k: v
                for k, v in os.environ.items()
                if k.startswith("OPENROUTER") or k.startswith("ETZAH")
            }
            if relevant_vars:
                logger.info(f"Found relevant env vars: {list(relevant_vars.keys())}")
            else:
                logger.warning("No OPENROUTER or ETZAH environment variables found at all")
            return False

        try:
            logger.info(f"Initializing ModelManager with API key (length: {len(api_key)})")
            self.model_manager = ModelManager(api_key)

            # Create orchestrator with all components
            logger.info("Creating conversation orchestrator...")
            self.orchestrator = ConversationOrchestrator(
                tool_registry=self.tool_registry,
                model_manager=self.model_manager,
                cache=self.cache,
            )

            logger.info("Model manager initialization complete")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize model manager: {e}", exc_info=True)
            return False

    def _setup_handlers(self):
        """Set up JSON-RPC handlers."""
        self.server.register_handler("initialize", self.handle_initialize)
        self.server.register_handler("tools/list", self.handle_tools_list)
        self.server.register_handler("tools/call", self.handle_tool_call)
        self.server.register_handler("ping", self.handle_ping)
        self.server.register_handler("server/discover", self.handle_discover)

    def handle_initialize(self, request_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Handle initialization request."""
        if not isinstance(params, dict):
            return create_error_response(
                request_id, ERROR_INVALID_PARAMS, "params must be an object when present"
            )

        self._load_env_file()

        api_key = os.environ.get("OPENROUTER_API_KEY")
        # A key a .env file introduced must not count as present: the decrypt is
        # deferred and the credential must still beat that value on the first
        # tool call. With a pre-startup key, other credential keys (e.g. the
        # Z.ai plan key, read once at manager construction) still have to load,
        # so decrypt before building; _set skips the env-set key itself.
        # Trade-off: an existing-orchestrator re-initialize skips the credential
        # reload, so a ZAI_CODING_API_KEY that never loaded (first decrypt
        # skipped or failed, e.g. TPM stall) is not retried in-process;
        # reconnect (a new process) recovers it. Accepted in the PR #81 review,
        # 2026-12-10.
        if api_key and "OPENROUTER_API_KEY" not in self._env_file_vars:
            if self.orchestrator is not None:
                logger.info(
                    "Re-initialize: orchestrator exists; skipping credential reload and rebuild"
                )
            else:
                logger.info(f"OPENROUTER_API_KEY found (length: {len(api_key)})")
                self._load_credentials()
                if not self._initialize_model_manager():
                    logger.warning("Model manager not initialized; tool calls will return errors")
        else:
            logger.info("Stored keys decrypt on the first tool call")

        # Negotiate protocol version: echo the client's version if we support
        # it, otherwise fall back to our latest supported version.
        client_version = params.get("protocolVersion", "")
        if client_version in LEGACY_PROTOCOL_VERSIONS:
            protocol_version = client_version
        else:
            protocol_version = LEGACY_PROTOCOL_VERSIONS[0]
            if client_version:
                logger.info(
                    f"Client requested protocolVersion={_bounded_echo(client_version)!r}; "
                    f"responding with supported version {protocol_version!r}"
                )

        return create_result_response(
            request_id,
            {
                "protocolVersion": protocol_version,
                "serverInfo": {
                    "name": "etzah-mcp-server",
                    "version": __version__,
                },
                "capabilities": {"tools": {}},
            },
        )

    def _protocol_version_error(
        self, request_id: Any, params: dict[str, Any]
    ) -> dict[str, Any] | None:
        """The protocol-channel error for an unusable request (non-object params,
        unsupported version), or None when the request may proceed.

        A modern client puts its version in
        `params._meta["io.modelcontextprotocol/protocolVersion"]` and the server
        checks it on every request, statelessly. A request that names no version
        is served. initialize never comes through here: it is the legacy
        channel, and a dual-era server answers it normally.
        """
        if not isinstance(params, dict):
            return create_error_response(
                request_id, ERROR_INVALID_PARAMS, "params must be an object when present"
            )
        meta = params.get("_meta") or {}
        requested = (
            meta.get("io.modelcontextprotocol/protocolVersion") if isinstance(meta, dict) else None
        )
        if requested is not None and requested not in MODERN_PROTOCOL_VERSIONS:
            return create_error_response(
                request_id,
                ERROR_UNSUPPORTED_PROTOCOL_VERSION,
                "Unsupported protocol version",
                {
                    "supported": list(MODERN_PROTOCOL_VERSIONS),
                    "requested": _bounded_echo(requested),
                },
            )
        return None

    def handle_discover(self, request_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Answer server/discover (MCP 2026-07-28): the modern client's first call."""
        version_error = self._protocol_version_error(request_id, params)
        if version_error is not None:
            return version_error

        # The instructions name the same tools tools/list serves, from the same source.
        tool_names = sorted(t["name"] for t in self.tool_registry.get_mcp_tool_definitions())
        instructions = (
            f"Tools: {', '.join(tool_names)}. Every tool accepts an optional model "
            "override; set_model changes the default. GLM models route via the Z.ai "
            "coding plan; everything else via OpenRouter."
        )

        return create_result_response(
            request_id,
            {
                "resultType": "complete",
                "supportedVersions": list(MODERN_PROTOCOL_VERSIONS),
                "capabilities": {"tools": {}},
                "_meta": {
                    "io.modelcontextprotocol/serverInfo": {
                        "name": "etzah-mcp-server",
                        "version": __version__,
                    }
                },
                "instructions": instructions,
            },
        )

    def handle_ping(self, request_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Handle liveness ping (MCP spec: empty-object result)."""
        version_error = self._protocol_version_error(request_id, params)
        if version_error is not None:
            return version_error
        return create_result_response(request_id, {})

    def handle_tools_list(self, request_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Handle tool list request."""
        version_error = self._protocol_version_error(request_id, params)
        if version_error is not None:
            return version_error

        # Get tool definitions from registry
        tool_defs = self.tool_registry.get_mcp_tool_definitions()

        # Convert to tool list format
        tools = []
        for tool_def in tool_defs:
            tools.append(
                {
                    "name": tool_def["name"],
                    "description": tool_def["description"],
                    "inputSchema": tool_def["inputSchema"],
                }
            )

        return create_result_response(request_id, {"tools": tools})

    def handle_tool_call(self, request_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Handle tool execution request.

        Protocol failures return a JSON-RPC error (-32602): a missing,
        non-string or unknown tool name never reaches the orchestrator.
        Controlled tool failures — no orchestrator to run the tool, or a tool
        that reports its own failure — return a result with ``isError: true``
        per MCP spec; without that flag, clients treat failed tool runs as
        successful. An unhandled crash propagates to the JSON-RPC layer,
        which maps it to a -32603 internal error.
        """
        version_error = self._protocol_version_error(request_id, params)
        if version_error is not None:
            return version_error

        started = time.monotonic()
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})

        logger.info(f"Executing tool: {_bounded_echo(tool_name)!r}")

        if tool_name is None or tool_name == "":
            log_tool_call(
                tool="",
                model=None,
                route="none",
                duration_ms=(time.monotonic() - started) * 1000,
                result="error",
                error_type="MissingToolName",
            )
            return create_error_response(request_id, ERROR_INVALID_PARAMS, "Tool name is required")

        if not isinstance(tool_name, str):
            log_tool_call(
                tool=tool_name,
                model=None,
                route="none",
                duration_ms=(time.monotonic() - started) * 1000,
                result="error",
                error_type="InvalidParameter",
            )
            return create_error_response(
                request_id, ERROR_INVALID_PARAMS, "Tool name must be a string"
            )

        if self.tool_registry.get_tool(tool_name) is None:
            log_tool_call(
                tool=tool_name,
                model=None,
                route="none",
                duration_ms=(time.monotonic() - started) * 1000,
                result="error",
                error_type="UnknownTool",
            )
            return create_error_response(
                request_id, ERROR_INVALID_PARAMS, f"Unknown tool: {sanitize_tool(tool_name)}"
            )

        if not self.orchestrator and (
            self._last_key_retry is None
            or time.monotonic() - self._last_key_retry >= KEY_RETRY_COOLDOWN_SECONDS
        ):
            # The decrypt is deferred to this first tool call, and a start whose
            # decrypt failed or was skipped retries (at most once per cooldown)
            # instead of waiting for a reconnect.
            self._last_key_retry = time.monotonic()
            logger.info(f"No model manager; retrying credential load before running {tool_name}")
            self._load_credentials()
            self._initialize_model_manager()

        if not self.orchestrator:
            log_tool_call(
                tool=str(tool_name),
                model=None,
                route="none",
                duration_ms=(time.monotonic() - started) * 1000,
                result="error",
                error_type="OrchestratorUnavailable",
            )
            if os.getenv("OPENROUTER_API_KEY"):
                return _tool_error(
                    request_id,
                    "Etzah has an OpenRouter API key but could not start its model manager; "
                    "the etzah log has the error. Fix it, then reconnect etzah "
                    "(/mcp → etzah → Reconnect).",
                )
            return _tool_error(
                request_id,
                "Etzah has no OpenRouter API key. Decrypting the stored credentials failed "
                "(the etzah log names the cause), or none are stored "
                "(scripts/set-secret.sh OPENROUTER_API_KEY). Reconnect etzah "
                "(/mcp → etzah → Reconnect) to retry; if the TPM is stuck, a reboot clears it.",
            )

        import asyncio

        # A client that wants progress for this call sends a token to quote back
        meta = params.get("_meta") or {}
        progress_token = meta.get("progressToken") if isinstance(meta, dict) else None
        reporting = (
            progress_reporter(self._progress_sender(progress_token))
            if progress_token is not None
            else nullcontext()
        )

        # Always create a fresh event loop for the sync bridge. Relying on
        # asyncio.get_event_loop() is unsafe on Python 3.12+ where it may
        # raise DeprecationWarning or return an unrelated loop.
        loop = asyncio.new_event_loop()
        try:
            with reporting:
                output = loop.run_until_complete(
                    self.orchestrator.execute_tool(
                        tool_name=tool_name, parameters=arguments, request_id=request_id
                    )
                )
        finally:
            # An unhandled crash is a protocol failure: it propagates to the
            # JSON-RPC layer, which maps it to a -32603 internal error.
            loop.close()

        if output.success:
            return create_result_response(
                request_id,
                {"content": [{"type": "text", "text": output.result or ""}], "isError": False},
            )
        return _tool_error(request_id, output.error or "Unknown error")

    def _progress_sender(self, progress_token: Any) -> ProgressCallback:
        """A progress callback that sends notifications/progress for this token."""

        def send(progress: float, total: float | None, message: str | None) -> None:
            notification: dict[str, Any] = {"progressToken": progress_token, "progress": progress}
            if total is not None:
                notification["total"] = total
            if message is not None:
                notification["message"] = message
            self.server.send_notification("notifications/progress", notification)

        return send

    def run(self):
        """Run the MCP server."""
        logger.info(f"Starting Etzah MCP Server v{__version__} (Modular)")

        # Configure unbuffered, explicitly UTF-8 output for proper MCP
        # communication; a non-ASCII request under a C/POSIX locale must not
        # garble on decode, so the reading side is pinned too. stdin also
        # decodes with errors="replace": a strict decode raises on a line that
        # is not UTF-8, and _read_message maps that exception to None, which
        # its caller takes for EOF and shuts the server down silently. With
        # replace, both outcomes beat a dead server: bad bytes that break the
        # JSON structure become U+FFFD and json.loads rejects the line, so the
        # client gets a -32700 parse error; bad bytes inside a string value
        # survive as U+FFFD, the line still parses, and the request is served
        # with the client's bytes replaced — the server staying alive beats
        # textual fidelity.
        sys.stdin = os.fdopen(sys.stdin.fileno(), "r", encoding="utf-8", errors="replace")
        sys.stdout = os.fdopen(sys.stdout.fileno(), "w", 1, encoding="utf-8")
        sys.stderr = os.fdopen(sys.stderr.fileno(), "w", 1, encoding="utf-8")

        # Run the JSON-RPC server
        self.server.run()


def main():
    """Main entry point."""
    # Create logs directory if it doesn't exist
    log_dir = os.path.expanduser("~/.claude-mcp-servers/etzah/logs")
    os.makedirs(log_dir, exist_ok=True)

    # Configure logging with both stderr and file output
    log_file = os.path.join(log_dir, "etzah-mcp-server.log")

    # Create handlers
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stderr),
        RotatingFileHandler(
            log_file,
            mode="a",
            encoding="utf-8",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,  # Keep 5 backup files
        ),
    ]

    # Configure logging
    # Use DEBUG level if ETZAH_DEBUG env var is set, otherwise INFO
    log_level = logging.DEBUG if os.getenv("ETZAH_DEBUG") else logging.INFO
    logging.basicConfig(
        level=log_level,
        format=LOG_FORMAT,
        handlers=handlers,
        force=True,  # Ensure logging is configured even if already configured elsewhere
    )

    logger.info(f"Logging to file: {log_file}")

    try:
        server = EtzahMCPServer()
        server.run()
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
