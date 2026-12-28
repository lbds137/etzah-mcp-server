"""
Standalone JSON-RPC 2.0 implementation for MCP servers.
"""

import json
import logging
import queue
import sys
import threading
from collections.abc import Callable
from typing import Any, NamedTuple

from .cancellation import CallCancelled, CancelToken, cancellable

logger = logging.getLogger(__name__)

# How long the end of input waits for the worker. A model call is cancelled then
# and ends at once; what may still run is short local work.
SHUTDOWN_WAIT_SECONDS = 10.0

# JSON-RPC 2.0 constants
JSONRPC_VERSION = "2.0"
ERROR_PARSE = -32700
ERROR_INVALID_REQUEST = -32600
ERROR_METHOD_NOT_FOUND = -32601
ERROR_INVALID_PARAMS = -32602
ERROR_INTERNAL = -32603
# Outside the JSON-RPC reserved range: MCP's UnsupportedProtocolVersionError
ERROR_UNSUPPORTED_PROTOCOL_VERSION = -32022


class JsonRpcRequest:
    """JSON-RPC 2.0 Request"""

    def __init__(self, data: dict):
        self.jsonrpc = data.get("jsonrpc", JSONRPC_VERSION)
        self.method = data.get("method")
        self.params = data.get("params", {})
        self.id = data.get("id")

        # Validate
        if self.jsonrpc != JSONRPC_VERSION:
            raise ValueError(f"Invalid JSON-RPC version: {self.jsonrpc}")
        if not self.method:
            raise ValueError("Missing method")


class JsonRpcResponse:
    """JSON-RPC 2.0 Response"""

    def __init__(self, result: Any = None, error: dict[str, Any] | None = None, id: Any = None):
        self.jsonrpc = JSONRPC_VERSION
        self.id = id
        if error is not None:
            self.error = error
        else:
            self.result = result

    def to_dict(self) -> dict:
        d = {"jsonrpc": self.jsonrpc, "id": self.id}
        if hasattr(self, "error"):
            d["error"] = self.error
        else:
            d["result"] = self.result if hasattr(self, "result") else None
        return d


class JsonRpcError:
    """JSON-RPC 2.0 Error"""

    def __init__(self, code: int, message: str, data: Any = None):
        self.code = code
        self.message = message
        self.data = data

    def to_dict(self) -> dict:
        d = {"code": self.code, "message": self.message}
        if self.data is not None:
            d["data"] = self.data
        return d


class _Message(NamedTuple):
    """A line from the client, waiting for the worker or running on it."""

    line: str
    key: str | CancelToken
    token: CancelToken


def _id_key(request_id: Any) -> str | None:
    """A key that keeps 1 and "1" apart; None for what MCP does not allow as an id."""
    if isinstance(request_id, bool) or not isinstance(request_id, (str, int)):
        return None
    return json.dumps(request_id)


class JsonRpcServer:
    """
    A JSON-RPC 2.0 server over stdio.
    Compatible with MCP protocol expectations.

    run() reads stdin; one worker thread runs the requests in order and is the
    only one to write to stdout, so messages never mix. Reading beside the
    running request is what lets a cancel for it be seen.
    """

    def __init__(self, server_name: str):
        self.server_name = server_name
        self._handlers: dict[str, Callable] = {}
        self._running = False
        # Messages read and not yet answered. A request that the client may
        # cancel is keyed by its id, anything else by its own token.
        self._open: dict[str | CancelToken, CancelToken] = {}
        self._open_lock = threading.Lock()
        self._inbox: queue.SimpleQueue[_Message | None] = queue.SimpleQueue()

    def register_handler(self, method: str, handler: Callable):
        """Register a handler for a JSON-RPC method."""
        logger.debug(f"Registering handler for method: {method}")
        self._handlers[method] = handler

    def _read_message(self) -> str | None:
        """Read a single line from stdin."""
        try:
            line = sys.stdin.readline()
            if not line:
                return None
            return line.strip()
        except Exception as e:
            logger.error(f"Error reading from stdin: {e}")
            return None

    def _write_message(self, message: dict):
        """Write a JSON message to stdout."""
        try:
            print(json.dumps(message), flush=True)
        except Exception as e:
            logger.error(f"Error writing to stdout: {e}")

    def send_notification(self, method: str, params: dict[str, Any]) -> None:
        """Send a notification (a message with no id) to the client.

        Handlers may call this while they run, e.g. for progress: it is written
        before their response, from the same thread.
        """
        self._write_message({"jsonrpc": JSONRPC_VERSION, "method": method, "params": params})

    def _process_request(self, request_str: str) -> dict | None:
        """Process a single JSON-RPC message. Returns None for notifications.

        Per JSON-RPC 2.0 §4.1, a message lacking the "id" member is a
        notification and the server MUST NOT reply to it. Handlers are still
        invoked for side effects; their return value is discarded.
        """
        request_id = None
        is_notification = False

        try:
            # Parse JSON
            try:
                request_data = json.loads(request_str)
            except json.JSONDecodeError as e:
                # Can't determine notification status on unparseable input;
                # spec permits an error response with null id for parse errors.
                return JsonRpcResponse(
                    error=JsonRpcError(ERROR_PARSE, f"Parse error: {e}").to_dict()
                ).to_dict()

            # A message is one JSON object. An array is a batch, which MCP
            # dropped and this server never ran: refuse it as an invalid
            # request (null id, as for a parse error) instead of crashing on it.
            if not isinstance(request_data, dict):
                reason = (
                    "batch requests are not supported"
                    if isinstance(request_data, list)
                    else "a request must be a JSON object"
                )
                return JsonRpcResponse(
                    error=JsonRpcError(
                        ERROR_INVALID_REQUEST, f"Invalid request: {reason}"
                    ).to_dict()
                ).to_dict()

            # A notification has no "id" member (distinct from id == null)
            is_notification = "id" not in request_data

            # Parse request
            try:
                request = JsonRpcRequest(request_data)
                request_id = request.id
            except ValueError as e:
                if is_notification:
                    logger.debug(f"Ignoring malformed notification: {e}")
                    return None
                return JsonRpcResponse(
                    error=JsonRpcError(ERROR_INVALID_REQUEST, str(e)).to_dict(), id=request_id
                ).to_dict()

            # Find handler
            handler = self._handlers.get(request.method) if request.method else None
            if not handler:
                if is_notification:
                    logger.debug(f"Ignoring unhandled notification: {request.method}")
                    return None
                return JsonRpcResponse(
                    error=JsonRpcError(
                        ERROR_METHOD_NOT_FOUND, f"Method not found: {request.method}"
                    ).to_dict(),
                    id=request_id,
                ).to_dict()

            # Execute handler
            try:
                result = handler(request_id, request.params)
            except Exception as e:
                logger.error(f"Handler error for {request.method}: {e}", exc_info=True)
                if is_notification:
                    return None
                return JsonRpcResponse(
                    error=JsonRpcError(ERROR_INTERNAL, f"Internal error: {str(e)}").to_dict(),
                    id=request_id,
                ).to_dict()

            if is_notification:
                return None
            return result

        except Exception as e:
            logger.error(f"Unexpected error processing request: {e}", exc_info=True)
            if is_notification:
                return None
            return JsonRpcResponse(
                error=JsonRpcError(ERROR_INTERNAL, f"Internal error: {str(e)}").to_dict(),
                id=request_id,
            ).to_dict()

    def run(self):
        """Read messages until stdin ends, while a worker thread answers them."""
        logger.info(f"Starting JSON-RPC server '{self.server_name}'...")
        self._running = True
        worker = threading.Thread(target=self._work, name="etzah-requests", daemon=True)
        worker.start()

        try:
            while self._running:
                line = self._read_message()
                if line is None:
                    logger.info("EOF reached, shutting down")
                    break
                if line:
                    self._receive(line)
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt, shutting down")

        # Nobody waits for a model's answer any more. What needs no model is
        # still answered: a script may send its requests and close stdin.
        with self._open_lock:
            unanswered = list(self._open.values())
        for token in unanswered:
            token.cancel()
        self._inbox.put(None)
        worker.join(SHUTDOWN_WAIT_SECONDS)
        if worker.is_alive():
            logger.warning("Exiting while a request is still running")

        logger.info("Server stopped")

    def _receive(self, line: str) -> None:
        """Queue a message for the worker; act on a cancel right away."""
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            message = None  # the worker answers it with an error
        if not isinstance(message, dict):
            message = {}

        if message.get("method") == "notifications/cancelled" and "id" not in message:
            self._cancel(message.get("params"))
            return

        token = CancelToken()
        key: str | CancelToken = token
        # MCP: initialize must not be cancelled
        if message.get("method") != "initialize":
            key = _id_key(message.get("id")) or token
        with self._open_lock:
            if key in self._open:
                key = token  # an id used twice: a cancel means the first one
            self._open[key] = token
        self._inbox.put(_Message(line, key, token))

    def _cancel(self, params: Any) -> None:
        """Stop the request a cancel names, unless it is unknown or already answered."""
        key = _id_key(params.get("requestId")) if isinstance(params, dict) else None
        if key is None:
            logger.debug("Ignoring a cancel without a usable requestId")
            return
        # Taking the request out of _open decides the race with its reply: taken
        # here, _work writes none; taken there first, this cancel is too late.
        with self._open_lock:
            token = self._open.pop(key, None)
        if token is None:
            logger.debug("Ignoring a cancel for a request that is not open")
            return
        logger.info("Request cancelled by the client")
        token.cancel()

    def _work(self) -> None:
        """Run the queued messages one at a time and write their replies."""
        while (message := self._inbox.get()) is not None:
            with self._open_lock:
                # Compared by token: after a cancel the client may use the id again
                if self._open.get(message.key) is not message.token:
                    continue  # cancelled while it waited
            response = None
            try:
                with cancellable(message.token):
                    response = self._process_request(message.line)
            except CallCancelled:
                pass
            except Exception as e:
                logger.error(f"Server error: {e}", exc_info=True)
            with self._open_lock:
                answer = self._open.get(message.key) is message.token
                if answer:
                    del self._open[message.key]
            if answer and response:
                self._write_message(response)

    def stop(self):
        """Stop the server."""
        self._running = False


# MCP-compatible type definitions (simple dicts instead of Pydantic)
def create_text_content(text: str) -> dict:
    """Create a text content object."""
    return {"type": "text", "text": text}


def create_tool(name: str, description: str, input_schema: dict) -> dict:
    """Create a tool definition."""
    return {"name": name, "description": description, "inputSchema": input_schema}


def create_error_response(request_id: Any, code: int, message: str, data: Any = None) -> dict:
    """Create an error response. ``data`` carries structured details when set."""
    return {
        "jsonrpc": JSONRPC_VERSION,
        "id": request_id,
        "error": JsonRpcError(code, message, data).to_dict(),
    }


def create_result_response(request_id: Any, result: Any) -> dict:
    """Create a result response."""
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}
