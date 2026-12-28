"""Stopping a tool call in flight when the client cancels it or goes away.

The JSON-RPC server gives each request a CancelToken and binds it to the
context the request runs in, so it reaches the providers, also on a debate's
worker threads, without being passed along. A provider's blocking call ends
when the token is cancelled, and CallCancelled unwinds the tool from there.
"""

import logging
import socket
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from typing import Any

from openai import DefaultHttpxClient

logger = logging.getLogger(__name__)


class CallCancelled(BaseException):
    """The request this code works for was cancelled.

    Not an Exception: the handlers that turn a failed model call into a retry,
    a fallback or an error text must not catch it.
    """


class CancelToken:
    """One request's cancel switch. It can be thrown from any thread, once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._callbacks: list[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            callback()

    def on_cancel(self, callback: Callable[[], None]) -> None:
        """Run callback on cancel, or now if that has already happened."""
        with self._lock:
            if not self._cancelled:
                self._callbacks.append(callback)
                return
        callback()

    def check(self) -> None:
        if self._cancelled:
            raise CallCancelled


_current: ContextVar[CancelToken | None] = ContextVar("etzah_cancel_token", default=None)


@contextmanager
def cancellable(token: CancelToken) -> Iterator[None]:
    """Bind token to the work done inside this block."""
    reset = _current.set(token)
    try:
        yield
    finally:
        _current.reset(reset)


def current_token() -> CancelToken | None:
    """The token of the request this code works for; None outside the server loop."""
    return _current.get()


def check_cancelled() -> None:
    """Raise CallCancelled if the current request has been cancelled."""
    token = _current.get()
    if token is not None:
        token.check()


def run_abortable[T](call: Callable[[], T]) -> T:
    """Run a blocking call that a cancel must not have to wait for.

    It runs on a thread of its own. On cancel this function raises at once, also
    while the call is stuck in a DNS lookup or a connect that nothing can
    interrupt, and what the call still returns or raises is dropped. So call
    must change nothing outside itself.
    """
    token = _current.get()
    if token is None:
        return call()
    token.check()

    settled = threading.Event()
    result: list[T] = []
    error: list[BaseException] = []

    def work() -> None:
        try:
            result.append(call())
        except BaseException as e:
            error.append(e)
        finally:
            settled.set()

    token.on_cancel(settled.set)
    context = copy_context()
    threading.Thread(target=context.run, args=(work,), name="etzah-call", daemon=True).start()
    settled.wait()
    token.check()
    if error:
        raise error[0]
    return result[0]


def run_model_call[T](provider: str, model: str, call: Callable[[], T]) -> T:
    """run_abortable for a remote model call, noting that a cancelled one may be billed."""
    try:
        return run_abortable(call)
    except CallCancelled:
        logger.warning(
            f"Cancelled the {provider} call to {model}; "
            "if the request had already been sent, it may still be billed"
        )
        raise


def abortable_http_client() -> DefaultHttpxClient:
    """The SDK's own HTTP client, with requests that end when their token is cancelled."""
    return DefaultHttpxClient(event_hooks={"request": [_tie_connection_to_token]})


def _tie_connection_to_token(request: Any) -> None:
    # A connection of its own for each request: closing it then ends that
    # request and no other. Model calls are too far apart to gain from reuse.
    request.headers["Connection"] = "close"
    token = _current.get()
    if token is None:
        return

    def trace(event: str, info: dict[str, Any]) -> None:
        if event.endswith(("connect_tcp.complete", "start_tls.complete")):
            connection = info["return_value"].get_extra_info("socket")
            token.on_cancel(lambda: _shut_down(connection))
        elif event.endswith(("connect_tcp.started", "send_request_headers.started")):
            # Nothing is sent for a request that was cancelled before or while
            # it connected
            token.check()

    request.extensions["trace"] = trace


def _shut_down(connection: socket.socket) -> None:
    """End the connection under a thread that is reading from it.

    close() would not wake that thread; shutdown() does. The plain socket's
    method is called because ssl's own first drops the TLS state in use there.
    """
    try:
        socket.socket.shutdown(connection, socket.SHUT_RDWR)
    except OSError:
        pass  # already closed
