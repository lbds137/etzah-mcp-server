"""Orchestrator: runs tools, caches results that may be reused, and counts executions."""

import logging
import time
from typing import Any

from ..cancellation import CallCancelled
from ..services.cache import ResponseCache
from ..tools.base import ToolOutput
from .observability import (
    log_tool_call,
    sanitize_tool,
    summarize_trace,
    tool_call_trace,
    total_tokens,
)
from .registry import ToolRegistry

logger = logging.getLogger(__name__)

# JSON Schema type name -> (Python types, wording for the error)
_JSON_TYPES: dict[str, tuple[tuple[type, ...], str]] = {
    "string": ((str,), "a string"),
    "integer": ((int,), "an integer"),
    "number": ((int, float), "a number"),
    "boolean": ((bool,), "a boolean"),
    "array": ((list,), "an array"),
    "object": ((dict,), "an object"),
}


def _wanted_instead(value: Any, type_name: Any) -> str | None:
    """'a string' when the value is not of that schema type, else None.

    A type name this check does not know accepts anything.
    """
    known = _JSON_TYPES.get(type_name) if isinstance(type_name, str) else None
    if known is None:
        return None
    python_types, wording = known
    # bool is an int in Python, not in JSON
    wrong = isinstance(value, bool) and type_name != "boolean"
    return wording if wrong or not isinstance(value, python_types) else None


def whole_integers(schema: Any, parameters: dict[str, Any]) -> dict[str, Any]:
    """The arguments, with a whole number sent as 5.0 for an integer made 5.

    Only a top-level "type": "integer", the one form the tools use.

    JSON Schema counts 5.0 as an integer; Python's slices and ranges do not.
    """
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict):
        return parameters
    whole = {
        name: int(value)
        for name, value in parameters.items()
        if isinstance(value, float)
        and value.is_integer()
        and isinstance(properties.get(name), dict)
        and properties[name].get("type") == "integer"
    }
    return {**parameters, **whole}


def parameter_error(schema: Any, parameters: dict[str, Any]) -> str | None:
    """The first way the arguments break the tool's schema, or None.

    Checks what the tools rely on and no more: the type of each top-level
    argument, the type of an array's items, and `minimum`. null counts as
    "not given". Tools keep their own checks for everything else.
    """
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict):
        return None
    for name, spec in properties.items():
        value = parameters.get(name)
        if value is None or not isinstance(spec, dict):
            continue
        wanted = _wanted_instead(value, spec.get("type"))
        if wanted:
            return f"'{name}' must be {wanted}"
        items = spec.get("items")
        if isinstance(value, list) and isinstance(items, dict):
            for item in value:
                wanted = _wanted_instead(item, items.get("type"))
                if wanted:
                    return f"every item of '{name}' must be {wanted}"
        minimum = spec.get("minimum")
        if (
            isinstance(minimum, int | float)
            and isinstance(value, int | float)
            and not isinstance(value, bool)
            and value < minimum
        ):
            return f"'{name}' must be at least {minimum}"
    return None


class ConversationOrchestrator:
    """Runs tools for the server, with caching and execution counts."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        model_manager: Any,
        cache: ResponseCache | None = None,
    ):
        self.tool_registry = tool_registry
        self.model_manager = model_manager
        self.cache = cache or ResponseCache()
        self.total_executions = 0
        self.successful_executions = 0
        self.total_execution_ms = 0.0

    async def execute_tool(
        self, tool_name: object, parameters: dict[str, Any], request_id: str | None = None
    ) -> ToolOutput:
        """Execute a single tool, serving a cached result when the tool allows it."""
        call_started = time.monotonic()
        req_private_only = isinstance(parameters, dict) and parameters.get("private_only") is True

        # handle_tool_call pre-validates the name; this copy stays for direct execute_tool callers.
        if not isinstance(tool_name, str):
            safe_name = sanitize_tool(tool_name)
            output = ToolOutput(success=False, error="Tool name must be a string")
            output.tool_name = safe_name
            self._log_early_error(tool_name, call_started, "InvalidParameter")
            return output

        tool = self.tool_registry.get_tool(tool_name)
        if not tool:
            safe_name = sanitize_tool(tool_name)
            output = ToolOutput(success=False, error=f"Unknown tool: {safe_name}")
            output.tool_name = safe_name
            self._log_early_error(tool_name, call_started, "UnknownTool")
            return output

        if not isinstance(parameters, dict):
            output = ToolOutput(success=False, error="Tool parameters must be an object")
            output.tool_name = tool_name
            self._log_early_error(tool_name, call_started, "InvalidParameter")
            return output

        if "private_only" in parameters:
            props = tool.input_schema.get("properties", {})
            if "private_only" not in props:
                output = ToolOutput(
                    success=False,
                    error=f"Tool '{tool_name}' does not accept 'private_only'",
                )
                output.tool_name = tool_name
                self._log_early_error(tool_name, call_started, "InvalidParameter")
                return output
            if not isinstance(parameters["private_only"], bool):
                output = ToolOutput(success=False, error="private_only must be a boolean")
                output.tool_name = tool_name
                self._log_early_error(tool_name, call_started, "InvalidParameter")
                return output

        parameters = whole_integers(tool.input_schema, parameters)
        problem = parameter_error(tool.input_schema, parameters)
        if problem:
            output = ToolOutput(success=False, error=problem)
            output.tool_name = tool_name
            self._log_early_error(tool_name, call_started, "InvalidParameter")
            return output

        cached_result: ToolOutput | None = None
        with tool_call_trace() as trace:
            try:
                cache_key = self._cache_key(tool, tool_name, parameters)
                if cache_key:
                    cached = self.cache.get(cache_key)
                    if cached:
                        cached_result = cached
                if cached_result is None:
                    output = await tool.execute(parameters)
                    elapsed_ms = (time.monotonic() - call_started) * 1000
                    output.execution_time_ms = elapsed_ms
                    records = trace.snapshot()
                    (
                        traced_model,
                        traced_route,
                        fallback,
                        any_private,
                        traced_error_type,
                        calls,
                    ) = summarize_trace(records)
                    if output.model_used is None and traced_model is not None:
                        output.model_used = traced_model
                    # Any reply that stopped at the output limit makes the result partial
                    truncated = any(record.truncated for record in records)
                    tokens_in, tokens_out = total_tokens(records)

                    # A tool can veto caching one result, e.g. a partial one
                    if (
                        cache_key
                        and output.success
                        and not truncated
                        and output.metadata.get("cacheable", True)
                    ):
                        self.cache.set(cache_key, output)

                    self.total_executions += 1
                    if output.success:
                        self.successful_executions += 1
                    self.total_execution_ms += elapsed_ms
            except (Exception, CallCancelled) as exc:
                elapsed_ms = (time.monotonic() - call_started) * 1000
                records = trace.snapshot()
                (
                    traced_model,
                    traced_route,
                    fallback,
                    any_private,
                    _,
                    calls,
                ) = summarize_trace(records)
                tokens_in, tokens_out = total_tokens(records)
                log_tool_call(
                    tool=tool_name,
                    model=traced_model,
                    route=traced_route,
                    duration_ms=elapsed_ms,
                    result="error",
                    fallback=fallback,
                    private_only=req_private_only or any_private,
                    error_type=type(exc).__name__,
                    calls=calls,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                )
                raise

        if cached_result is not None:
            logger.info(f"Cache hit for {tool_name}")
            log_tool_call(
                tool=tool_name,
                model=cached_result.model_used,
                route="cache",
                duration_ms=(time.monotonic() - call_started) * 1000,
                result="ok" if cached_result.success else "error",
                private_only=req_private_only,
            )
            return cached_result

        log_tool_call(
            tool=tool_name,
            model=output.model_used,
            route=traced_route,
            duration_ms=elapsed_ms,
            result="ok" if output.success else "error",
            fallback=fallback,
            private_only=req_private_only or any_private,
            error_type=traced_error_type if not output.success else None,
            calls=calls,
            truncated=truncated,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

        return output

    def _log_early_error(self, tool_name: object, call_started: float, error_type: str) -> None:
        """Emit a single structured error log for an early-exit validation failure."""
        log_tool_call(
            tool=tool_name,
            model=None,
            route="none",
            duration_ms=(time.monotonic() - call_started) * 1000,
            result="error",
            error_type=error_type,
        )

    def _cache_key(self, tool: Any, tool_name: str, parameters: dict[str, Any]) -> str | None:
        """The cache key for this call, or None when the result must not be cached.

        The key names the model and normalized `private_only` state so non-private
        and private-only calls never share cached responses across boundaries.
        """
        if not tool.is_cacheable(parameters):
            return None
        model = parameters.get("model") or getattr(self.model_manager, "active_model", None)
        normalized_params = dict(parameters)
        private_only = bool(normalized_params.pop("private_only", False))
        return self.cache.create_key(
            tool_name,
            {
                "parameters": normalized_params,
                "model": model,
                "private_only": private_only,
            },
        )

    def get_execution_stats(self) -> dict[str, Any]:
        """Get statistics about tool executions."""
        total = self.total_executions
        successful = self.successful_executions
        failed = total - successful
        avg_time = self.total_execution_ms / total if total else 0.0

        return {
            "total_executions": total,
            "successful": successful,
            "failed": failed,
            "success_rate": successful / total if total > 0 else 0,
            "average_execution_time_ms": avg_time,
            "cache_stats": self.cache.get_stats(),
        }
