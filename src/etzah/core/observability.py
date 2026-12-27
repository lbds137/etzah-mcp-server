"""Structured single-line observability logging for MCP tool calls.

Observability hooks intentionally catch ``Exception`` (not ``BaseException`` such as
``asyncio.CancelledError``) so shutdown and cancellation are never masked.
"""

import json
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

MAX_LOGGED_MODEL_LEN = 256
MAX_LOGGED_TOOL_LEN = 256
MAX_LOGGED_REPR_LEN = 256


def _sanitize_model(model: str | None) -> str | None:
    """Truncate overly long model strings before logging."""
    if model is None:
        return None
    return model[:MAX_LOGGED_MODEL_LEN] if len(model) > MAX_LOGGED_MODEL_LEN else model


def sanitize_tool(tool: object) -> str:
    """Coerce a tool name to ``str`` and truncate it before logging."""
    text = str(tool)
    return text[:MAX_LOGGED_TOOL_LEN] if len(text) > MAX_LOGGED_TOOL_LEN else text


@dataclass(frozen=True)
class LLMCallRecord:
    """Per-call routing and outcome record emitted by ModelManager._generate."""

    model: str
    route: str
    duration_ms: float
    result: str
    fallback: bool = False
    private_only: bool = False
    error_type: str | None = None
    # The reply stopped at the model's output limit: incomplete, never cached
    truncated: bool = False
    # Tokens the provider reported for this call; None when it reported none
    tokens_in: int | None = None
    tokens_out: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record to a compact JSON-ready dict."""
        data: dict[str, Any] = {
            "model": _sanitize_model(self.model),
            "route": self.route,
            "duration_ms": round(max(0.0, float(self.duration_ms)), 1),
            "result": self.result,
        }
        if self.fallback:
            data["fallback"] = True
        if self.private_only:
            data["private_only"] = True
        if self.error_type is not None:
            data["error_type"] = self.error_type
        if self.truncated:
            data["truncated"] = True
        if self.tokens_in is not None:
            data["tokens_in"] = self.tokens_in
        if self.tokens_out is not None:
            data["tokens_out"] = self.tokens_out
        return data


class ToolCallTrace:
    """Thread-safe collector for LLM calls made within a single MCP tool call."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[LLMCallRecord] = []

    def record(self, entry: LLMCallRecord) -> None:
        """Append one LLM call record."""
        with self._lock:
            self._records.append(entry)

    def snapshot(self) -> list[LLMCallRecord]:
        """Return a shallow copy of recorded entries."""
        with self._lock:
            return list(self._records)


_current_trace: ContextVar[ToolCallTrace | None] = ContextVar("etzah_tool_call_trace", default=None)


@contextmanager
def tool_call_trace() -> Iterator[ToolCallTrace]:
    """Bind a fresh ToolCallTrace to the active context for one tool call."""
    trace = ToolCallTrace()
    token = _current_trace.set(trace)
    try:
        yield trace
    finally:
        _current_trace.reset(token)


def record_llm_call(entry: LLMCallRecord) -> None:
    """Record an LLM call into the active trace, or no-op outside a trace."""
    trace = _current_trace.get()
    if trace is not None:
        trace.record(entry)


def total_tokens(records: list[LLMCallRecord]) -> tuple[int | None, int | None]:
    """Tokens in and out summed over a tool call's LLM calls; None where none were reported."""
    reported_in = [r.tokens_in for r in records if r.tokens_in is not None]
    reported_out = [r.tokens_out for r in records if r.tokens_out is not None]
    return (
        sum(reported_in) if reported_in else None,
        sum(reported_out) if reported_out else None,
    )


def summarize_trace(
    records: list[LLMCallRecord],
) -> tuple[str | None, str, bool, bool, str | None, list[dict[str, Any]] | None]:
    """Summarize collected LLMCallRecords for a single tool_call log line."""
    if not records:
        return (None, "none", False, False, None, None)
    if len(records) == 1:
        r = records[0]
        return (
            _sanitize_model(r.model),
            r.route,
            r.fallback,
            r.private_only,
            r.error_type,
            None,
        )

    unique_models = list(dict.fromkeys(_sanitize_model(r.model) for r in records if r.model))
    model = unique_models[0] if len(unique_models) == 1 else ("multiple" if unique_models else None)
    unique_routes = list(dict.fromkeys(r.route for r in records if r.route))
    route = (
        unique_routes[0] if len(unique_routes) == 1 else ("multiple" if unique_routes else "none")
    )
    fallback = any(r.fallback for r in records)
    any_private = any(r.private_only for r in records)
    calls = [r.to_dict() for r in records]
    unique_errors = list(dict.fromkeys(r.error_type for r in records if r.error_type))
    error_type = (
        unique_errors[0] if len(unique_errors) == 1 else ("multiple" if unique_errors else None)
    )
    return (model, route, fallback, any_private, error_type, calls)


def log_tool_call(
    tool: object,
    model: str | None,
    route: str,
    duration_ms: float,
    result: str,
    *,
    fallback: bool = False,
    private_only: bool = False,
    error_type: str | None = None,
    calls: list[dict[str, Any]] | None = None,
    truncated: bool = False,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
) -> dict[str, Any]:
    """Emit one structured single-line JSON log record for an MCP tool call."""
    payload: dict[str, Any] = {
        "tool": sanitize_tool(tool),
        "model": _sanitize_model(model),
        "route": route,
        "duration_ms": round(max(0.0, float(duration_ms)), 1),
        "result": result,
    }
    if fallback:
        payload["fallback"] = True
    if private_only:
        payload["private_only"] = True
    if error_type:
        payload["error_type"] = error_type
    if truncated:
        payload["truncated"] = True
    if tokens_in is not None:
        payload["tokens_in"] = tokens_in
    if tokens_out is not None:
        payload["tokens_out"] = tokens_out
    if calls is not None:
        payload["calls"] = calls

    try:
        serialized = json.dumps(payload, separators=(",", ":"))
    except Exception as exc:
        try:
            logger.warning(
                "tool_call serialization failed for %s: %s",
                payload["tool"],
                type(exc).__name__,
            )
        except Exception:
            pass
        payload["serialization"] = "repr"
        try:
            serialized = json.dumps(
                payload,
                separators=(",", ":"),
                default=lambda o: repr(o)[:MAX_LOGGED_REPR_LEN],
            )
        except Exception:
            return payload

    try:
        logger.info("tool_call %s", serialized)
    except Exception:
        pass
    return payload
