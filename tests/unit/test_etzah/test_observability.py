"""Tests for structured single-line tool_call observability logging."""

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from etzah.core.observability import (
    MAX_LOGGED_MODEL_LEN,
    MAX_LOGGED_REPR_LEN,
    MAX_LOGGED_TOOL_LEN,
    LLMCallRecord,
    log_tool_call,
    record_llm_call,
    summarize_trace,
    tool_call_trace,
)
from etzah.core.orchestrator import ConversationOrchestrator
from etzah.core.registry import ToolRegistry
from etzah.manager import ModelManager
from etzah.providers.base import LLMProviderError, LLMResponse, RateLimitError
from etzah.providers.cli_sub import CLITimeoutError
from etzah.services.cache import ResponseCache
from etzah.tools.base import PRIVATE_ONLY_PROPERTY, MCPTool, ToolOutput
from etzah.tools.debate import DebateTool

OBS_LOGGER = "etzah.core.observability"


def extract_tool_calls(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    """Parse every ``tool_call <json>`` record emitted on the observability logger."""
    parsed: list[dict[str, Any]] = []
    for record in caplog.records:
        if record.name != OBS_LOGGER or record.levelno != logging.INFO:
            continue
        msg = record.getMessage()
        if not msg.startswith("tool_call "):
            continue
        assert "\n" not in msg and "\r" not in msg, f"Log line must be single-line: {msg!r}"
        payload = json.loads(msg[len("tool_call ") :])
        parsed.append(payload)
    return parsed


class _FakeLLMTool(MCPTool):
    """Minimal tool that calls a ModelManager once and maps LLMProviderError to ToolOutput."""

    def __init__(
        self,
        manager: ModelManager,
        *,
        tool_name: str = "ask",
        cacheable: bool = True,
        accept_private_only: bool = True,
        force_private_only: bool = False,
    ):
        self._manager = manager
        self._name = tool_name
        self._cacheable = cacheable
        self._accept_private_only = accept_private_only
        self._force_private_only = force_private_only
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "Fake LLM tool"

    @property
    def input_schema(self) -> dict[str, Any]:
        props: dict[str, Any] = {
            "prompt": {"type": "string"},
            "model": {"type": "string"},
        }
        if self._accept_private_only:
            props["private_only"] = PRIVATE_ONLY_PROPERTY
        return {"type": "object", "properties": props}

    def is_cacheable(self, parameters: dict[str, Any]) -> bool:
        return self._cacheable

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        self.calls += 1
        kwargs: dict[str, Any] = {"model": parameters.get("model")}
        if self._force_private_only or parameters.get("private_only") is True:
            kwargs["private_only"] = True
        try:
            content, _ = self._manager.generate_content(parameters.get("prompt", "Hello"), **kwargs)
            return ToolOutput(success=True, result=content)
        except LLMProviderError as err:
            return ToolOutput(success=False, error=str(err))


class _ZeroLLMTool(MCPTool):
    """Tool that makes zero LLM calls (like server_info)."""

    def __init__(self, tool_name: str = "server_info", *, accept_private_only: bool = False):
        self._name = tool_name
        self._accept_private_only = accept_private_only

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "Zero-LLM tool"

    @property
    def input_schema(self) -> dict[str, Any]:
        props: dict[str, Any] = {}
        if self._accept_private_only:
            props["private_only"] = PRIVATE_ONLY_PROPERTY
        return {"type": "object", "properties": props}

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        return ToolOutput(success=True, result="server ok")


class _RaisingTool(MCPTool):
    """Tool that raises an unhandled RuntimeError."""

    @property
    def name(self) -> str:
        return "boom_tool"

    @property
    def description(self) -> str:
        return "Raising tool"

    @property
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        raise RuntimeError("unexpected failure")


class _BrokenCacheableTool(MCPTool):
    """Tool that raises inside is_cacheable before execute runs."""

    @property
    def name(self) -> str:
        return "broken_cache"

    @property
    def description(self) -> str:
        return "Broken cacheable tool"

    @property
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    def is_cacheable(self, parameters: dict[str, Any]) -> bool:
        raise RuntimeError("cacheable boom")

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        return ToolOutput(success=True, result="unreachable")


class _ParallelMultiCallTool(MCPTool):
    """Simulates DebateTool invoking ModelManager concurrently via asyncio.to_thread."""

    def __init__(self, manager: ModelManager, models: list[str]):
        self._manager = manager
        self._models = models

    @property
    def name(self) -> str:
        return "debate"

    @property
    def description(self) -> str:
        return "Parallel multi-call tool"

    @property
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"private_only": PRIVATE_ONLY_PROPERTY}}

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        async def _call(model_id: str) -> str:
            text, _ = await asyncio.to_thread(
                self._manager.generate_content, f"Prompt for {model_id}", model=model_id
            )
            return text

        results = await asyncio.gather(*(_call(m) for m in self._models))
        return ToolOutput(success=True, result="\n".join(results))


def _make_orchestrator(manager: ModelManager, *tools: MCPTool) -> ConversationOrchestrator:
    registry = ToolRegistry()
    for tool in tools:
        registry._tools[tool.name] = tool
    return ConversationOrchestrator(
        tool_registry=registry, model_manager=manager, cache=ResponseCache()
    )


class TestObservabilityHelpers:
    """Direct unit tests for observability helpers and hygiene."""

    def test_record_outside_trace_is_noop(self):
        record_llm_call(
            LLMCallRecord(model="openai/gpt-5", route="openrouter", duration_ms=10.0, result="ok")
        )

    def test_summarize_trace_zero_one_and_many(self):
        assert summarize_trace([]) == (None, "none", False, False, None, None)

        single = LLMCallRecord(
            model="openai/gpt-5",
            route="openrouter",
            duration_ms=12.34,
            result="ok",
            private_only=True,
        )
        assert summarize_trace([single]) == ("openai/gpt-5", "openrouter", False, True, None, None)

        same_model_many = [
            LLMCallRecord(model="openai/gpt-5", route="openrouter", duration_ms=5.0, result="ok"),
            LLMCallRecord(model="openai/gpt-5", route="openrouter", duration_ms=6.0, result="ok"),
        ]
        model, route, fb, priv, err_type, calls = summarize_trace(same_model_many)
        assert (model, route, fb, priv, err_type) == (
            "openai/gpt-5",
            "openrouter",
            False,
            False,
            None,
        )
        assert calls is not None and len(calls) == 2

    def test_to_dict_includes_private_only_when_set(self):
        record = LLMCallRecord(
            model="m", route="openrouter", duration_ms=1.0, result="ok", private_only=True
        )
        plain = LLMCallRecord(model="m", route="openrouter", duration_ms=1.0, result="ok")

        data = record.to_dict()

        assert data["private_only"] is True
        assert "private_only" not in plain.to_dict()

    def test_control_chars_and_long_model_stay_single_line_valid_json(self, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        nasty_model = "vendor/model\nwith\r\nnewlines\x00" + ("x" * 400)

        payload = log_tool_call(
            tool="ask",
            model=nasty_model,
            route="openrouter",
            duration_ms=-5.0,
            result="ok",
        )

        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0] == payload
        assert len(entries[0]["model"]) == MAX_LOGGED_MODEL_LEN
        assert entries[0]["duration_ms"] == 0.0
        assert "fallback" not in entries[0]
        assert "private_only" not in entries[0]
        assert "error_type" not in entries[0]
        assert "calls" not in entries[0]

    def test_control_chars_and_long_tool_name_stay_single_line_valid_json(self, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        nasty_tool = "bad\ntool" + ("x" * 400)

        payload = log_tool_call(
            tool=nasty_tool,
            model=None,
            route="none",
            duration_ms=1.0,
            result="error",
            error_type="UnknownTool",
        )

        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0] == payload
        assert len(entries[0]["tool"]) == MAX_LOGGED_TOOL_LEN
        assert entries[0]["tool"].startswith("bad\ntool")

    def test_log_tool_call_accepts_non_string_tool(self, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)

        log_tool_call(
            tool=5,
            model=None,
            route="none",
            duration_ms=1.0,
            result="error",
            error_type="UnknownTool",
        )
        long_dict = {"k": "v" * 300}
        log_tool_call(
            tool=long_dict,
            model=None,
            route="none",
            duration_ms=1.0,
            result="error",
            error_type="UnknownTool",
        )

        entries = extract_tool_calls(caplog)
        assert len(entries) == 2
        assert entries[0]["tool"] == "5"
        assert len(entries[1]["tool"]) == MAX_LOGGED_TOOL_LEN
        assert entries[1]["tool"].startswith("{'k': 'vvv")

    def test_summarize_trace_many_surfaces_error_type(self):
        shared_errors = [
            LLMCallRecord(
                model="openai/gpt-5",
                route="openrouter",
                duration_ms=5.0,
                result="error",
                error_type="RateLimitError",
            ),
            LLMCallRecord(
                model="z-ai/glm-5.3",
                route="zai-plan",
                duration_ms=6.0,
                result="error",
                error_type="RateLimitError",
            ),
        ]
        _, _, _, _, shared_err, _ = summarize_trace(shared_errors)
        assert shared_err == "RateLimitError"

        mixed_errors = [
            LLMCallRecord(
                model="openai/gpt-5",
                route="openrouter",
                duration_ms=5.0,
                result="error",
                error_type="RateLimitError",
            ),
            LLMCallRecord(
                model="google/gemini-4-carbon",
                route="agy-cli",
                duration_ms=6.0,
                result="error",
                error_type="CLITimeoutError",
            ),
        ]
        _, _, _, _, mixed_err, _ = summarize_trace(mixed_errors)
        assert mixed_err == "multiple"

        partial_errors = [
            LLMCallRecord(
                model="openai/gpt-5",
                route="openrouter",
                duration_ms=5.0,
                result="error",
                error_type="RateLimitError",
            ),
            LLMCallRecord(
                model="google/gemini-4-carbon",
                route="openrouter",
                duration_ms=6.0,
                result="ok",
                error_type=None,
            ),
        ]
        _, _, _, _, partial_err, _ = summarize_trace(partial_errors)
        assert partial_err == "RateLimitError"

    def test_log_tool_call_swallows_emit_exception(self):
        with patch("etzah.core.observability.logger.info", side_effect=RuntimeError("boom")):
            payload = log_tool_call(
                tool="ask",
                model="openai/gpt-5",
                route="openrouter",
                duration_ms=1.0,
                result="ok",
            )
        assert payload["tool"] == "ask"
        assert payload["result"] == "ok"

    def test_log_tool_call_warns_on_serialization_failure(self, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        payload = log_tool_call(
            tool="ask",
            model="openai/gpt-5",
            route="openrouter",
            duration_ms=1.0,
            result="ok",
            calls=[{"unserializable": object()}],
        )
        assert payload["tool"] == "ask"
        assert payload["result"] == "ok"
        assert any(
            rec.levelno == logging.WARNING
            and "tool_call serialization failed for ask: TypeError" in rec.getMessage()
            for rec in caplog.records
        )
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["tool"] == "ask"
        assert entries[0]["result"] == "ok"
        assert entries[0]["serialization"] == "repr"
        assert entries[0]["calls"][0]["unserializable"].startswith("<object object at")

        class _BrokenRepr:
            def __repr__(self) -> str:
                raise RuntimeError("repr boom")

        caplog.clear()
        payload_broken = log_tool_call(
            tool="ask",
            model="openai/gpt-5",
            route="openrouter",
            duration_ms=1.0,
            result="ok",
            calls=[{"unserializable": _BrokenRepr()}],
        )
        assert payload_broken["tool"] == "ask"
        assert payload_broken["result"] == "ok"
        assert payload_broken.get("serialization") == "repr"
        assert any(
            rec.levelno == logging.WARNING
            and "tool_call serialization failed for ask: TypeError" in rec.getMessage()
            for rec in caplog.records
        )
        assert extract_tool_calls(caplog) == []

    def test_log_tool_call_caps_repr_fallback_length(self, caplog):
        """The repr fallback truncates each unserializable value to MAX_LOGGED_REPR_LEN."""
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)

        class _LongRepr:
            def __repr__(self) -> str:
                return "x" * 400

        log_tool_call(
            tool="ask",
            model="openai/gpt-5",
            route="openrouter",
            duration_ms=1.0,
            result="ok",
            calls=[{"big": _LongRepr()}],
        )
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert len(entries[0]["calls"][0]["big"]) == MAX_LOGGED_REPR_LEN
        assert entries[0]["serialization"] == "repr"


class TestRouteObservability:
    """Verify every ModelManager route, fallback, and gate emits the exact expected log."""

    @pytest.mark.asyncio
    @patch("etzah.manager.OpenRouterProvider")
    async def test_direct_openrouter_ok(self, or_cls, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        or_cls.return_value.generate.return_value = LLMResponse(
            content="answer text", model="openai/gpt-6-sol"
        )
        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, _FakeLLMTool(manager))

        out = await orch.execute_tool("ask", {"prompt": "hi", "model": "~openai/gpt-sol-latest"})
        assert out.success is True

        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        entry = entries[0]
        assert entry["tool"] == "ask"
        assert entry["model"] == "openai/gpt-6-sol"
        assert entry["route"] == "openrouter"
        assert entry["result"] == "ok"
        assert isinstance(entry["duration_ms"], float) and entry["duration_ms"] >= 0.0
        assert "fallback" not in entry
        assert "error_type" not in entry

    @pytest.mark.asyncio
    @patch.dict("os.environ", {"ZAI_CODING_API_KEY": "fake-zai-key"})
    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    async def test_zai_plan_direct_fallback_failure_and_unavailable(self, or_cls, zai_cls, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        zai = zai_cls.return_value
        zai.resolve.side_effect = lambda m: "glm-5.3" if "glm" in m else None
        zai.list_error = None
        zai.is_candidate.return_value = True
        openrouter = or_cls.return_value

        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, _FakeLLMTool(manager, cacheable=False))

        # 1) Z.ai plan direct hit
        zai.generate.return_value = LLMResponse(content="from zai", model="z-ai/glm-5.3")
        out = await orch.execute_tool("ask", {"prompt": "p1", "model": "~z-ai/glm-latest"})
        assert out.success is True
        entry = extract_tool_calls(caplog)[-1]
        assert entry["model"] == "z-ai/glm-5.3"
        assert entry["route"] == "zai-plan"
        assert entry["result"] == "ok"
        assert "fallback" not in entry

        # 2) Z.ai failure -> OpenRouter fallback success
        caplog.clear()
        zai.generate.side_effect = RateLimitError("quota")
        openrouter.generate.return_value = LLMResponse(content="from or", model="z-ai/glm-5.3")
        out = await orch.execute_tool("ask", {"prompt": "p2", "model": "~z-ai/glm-latest"})
        assert out.success is True
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["model"] == "z-ai/glm-5.3"
        assert entries[0]["route"] == "zai-plan->openrouter"
        assert entries[0]["fallback"] is True
        assert entries[0]["result"] == "ok"

        # 3) Z.ai failure -> OpenRouter fallback failure
        caplog.clear()
        openrouter.generate.side_effect = RateLimitError("or rate limited")
        out = await orch.execute_tool("ask", {"prompt": "p3", "model": "~z-ai/glm-latest"})
        assert out.success is False
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["model"] == "~z-ai/glm-latest"
        assert entries[0]["route"] == "zai-plan->openrouter"
        assert entries[0]["fallback"] is True
        assert entries[0]["result"] == "error"
        assert entries[0]["error_type"] == "RateLimitError"

        # 4) Z.ai model list unavailable -> OpenRouter
        caplog.clear()
        zai.resolve.side_effect = None
        zai.resolve.return_value = None
        zai.list_error = "HTTP 401"
        openrouter.generate.side_effect = None
        openrouter.generate.return_value = LLMResponse(content="from or", model="z-ai/glm-5.3")
        out = await orch.execute_tool("ask", {"prompt": "p4", "model": "~z-ai/glm-latest"})
        assert out.success is True
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["model"] == "z-ai/glm-5.3"
        assert entries[0]["route"] == "zai-unavailable->openrouter"
        assert entries[0]["fallback"] is True
        assert entries[0]["result"] == "ok"

    @pytest.mark.asyncio
    @patch("etzah.manager.AgyCliProvider")
    @patch("etzah.manager.OpenRouterProvider")
    async def test_agy_cli_direct_timeout_privacy_block_and_fallback(self, or_cls, agy_cls, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        agy_cls.is_enabled.return_value = True
        agy = agy_cls.return_value
        agy.name = "agy-cli"
        agy.resolve.side_effect = lambda m: (
            "gemini-4-carbon-high" if m in ("gemini-pro-latest", "custom-gemini") else None
        )
        openrouter = or_cls.return_value

        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, _FakeLLMTool(manager, cacheable=False))

        # 1) Direct hit
        agy.generate.return_value = LLMResponse(content="from agy", model="google/gemini-4-carbon")
        out = await orch.execute_tool("ask", {"prompt": "p1", "model": "gemini-pro-latest"})
        assert out.success is True
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["model"] == "google/gemini-4-carbon"
        assert entries[0]["route"] == "agy-cli"
        assert entries[0]["result"] == "ok"
        assert "fallback" not in entries[0]

        # 2) CLITimeoutError -> no fallback
        caplog.clear()
        agy.generate.side_effect = CLITimeoutError("timed out", "agy-cli")
        out = await orch.execute_tool("ask", {"prompt": "p2", "model": "gemini-pro-latest"})
        assert out.success is False
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["route"] == "agy-cli"
        assert entries[0]["result"] == "error"
        assert entries[0]["error_type"] == "CLITimeoutError"
        assert "fallback" not in entries[0]

        # 3) private_only fallback block -> agy-cli->privacy-gate
        caplog.clear()
        agy.generate.side_effect = RateLimitError("quota")
        out = await orch.execute_tool(
            "ask", {"prompt": "p3", "model": "custom-gemini", "private_only": True}
        )
        assert out.success is False
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["route"] == "agy-cli->privacy-gate"
        assert entries[0]["result"] == "error"
        assert entries[0]["private_only"] is True
        assert "fallback" not in entries[0]

        # 4) OpenRouter fallback success -> agy-cli->openrouter
        caplog.clear()
        agy.generate.side_effect = RateLimitError("quota")
        openrouter.generate.return_value = LLMResponse(
            content="from or", model="google/gemini-4-carbon"
        )
        out = await orch.execute_tool("ask", {"prompt": "p4", "model": "gemini-pro-latest"})
        assert out.success is True
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["model"] == "google/gemini-4-carbon"
        assert entries[0]["route"] == "agy-cli->openrouter"
        assert entries[0]["fallback"] is True
        assert entries[0]["result"] == "ok"

    @pytest.mark.asyncio
    @patch("etzah.manager.ClaudeCliProvider")
    @patch("etzah.manager.OpenRouterProvider")
    async def test_claude_cli_direct_and_fallback(self, or_cls, claude_cls, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        claude_cls.is_enabled.return_value = True
        claude = claude_cls.return_value
        claude.name = "claude-cli"
        claude.resolve.side_effect = lambda m: "sonnet" if "claude" in m else None
        openrouter = or_cls.return_value

        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, _FakeLLMTool(manager, cacheable=False))

        # 1) Direct hit
        claude.generate.return_value = LLMResponse(
            content="from claude", model="anthropic/claude-sonnet"
        )
        out = await orch.execute_tool("ask", {"prompt": "p1", "model": "claude-sonnet"})
        assert out.success is True
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["model"] == "anthropic/claude-sonnet"
        assert entries[0]["route"] == "claude-cli"
        assert entries[0]["result"] == "ok"
        assert "fallback" not in entries[0]

        # 2) OpenRouter fallback
        caplog.clear()
        claude.generate.side_effect = RateLimitError("quota")
        openrouter.generate.return_value = LLMResponse(
            content="from or", model="anthropic/claude-sonnet-4-6"
        )
        out = await orch.execute_tool("ask", {"prompt": "p2", "model": "claude-sonnet"})
        assert out.success is True
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["model"] == "anthropic/claude-sonnet-4-6"
        assert entries[0]["route"] == "claude-cli->openrouter"
        assert entries[0]["fallback"] is True
        assert entries[0]["result"] == "ok"

    @pytest.mark.asyncio
    @patch("etzah.manager.OpenRouterProvider")
    async def test_gate_rejections(self, _or_cls, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, _FakeLLMTool(manager, cacheable=False))

        # input-gate: NUL byte
        out = await orch.execute_tool("ask", {"prompt": "bad\x00prompt", "model": "openai/gpt-5"})
        assert out.success is False
        entry = extract_tool_calls(caplog)[-1]
        assert entry["route"] == "input-gate"
        assert entry["result"] == "error"
        assert entry["error_type"] == "LLMProviderError"

        # input-gate: empty prompt
        caplog.clear()
        out = await orch.execute_tool("ask", {"prompt": "   ", "model": "openai/gpt-5"})
        assert out.success is False
        entry = extract_tool_calls(caplog)[-1]
        assert entry["route"] == "input-gate"
        assert entry["result"] == "error"
        assert entry["error_type"] == "LLMProviderError"

        # policy-gate: excluded x-ai model
        caplog.clear()
        out = await orch.execute_tool("ask", {"prompt": "hello", "model": "x-ai/grok-4"})
        assert out.success is False
        entry = extract_tool_calls(caplog)[-1]
        assert entry["route"] == "policy-gate"
        assert entry["result"] == "error"
        assert entry["error_type"] == "LLMProviderError"

        # privacy-gate: unlisted vendor under private_only=True
        caplog.clear()
        out = await orch.execute_tool(
            "ask", {"prompt": "hello", "model": "~moonshotai/kimi-latest", "private_only": True}
        )
        assert out.success is False
        entry = extract_tool_calls(caplog)[-1]
        assert entry["route"] == "privacy-gate"
        assert entry["result"] == "error"
        assert entry["error_type"] == "LLMProviderError"
        assert entry["private_only"] is True

    @patch.dict("os.environ", {"ZAI_CODING_API_KEY": "fake-zai-key"})
    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_unexpected_exception_records_once_without_double_recording(self, or_cls, zai_cls):
        zai = zai_cls.return_value
        zai.resolve.side_effect = lambda m: "glm-5.3" if "glm" in m else None
        zai.list_error = None
        openrouter = or_cls.return_value
        manager = ModelManager(api_key="fake-or-key")

        # Unexpected exception on Z.ai direct call
        zai.generate.side_effect = ValueError("unexpected zai boom")
        with tool_call_trace() as trace:
            with pytest.raises(ValueError, match="unexpected zai boom"):
                manager.generate_content("hi", model="~z-ai/glm-latest")
        records = trace.snapshot()
        assert len(records) == 1
        assert records[0].route == "zai-plan"
        assert records[0].result == "error"
        assert records[0].error_type == "ValueError"
        assert records[0].fallback is False

        # Unexpected exception on Z.ai -> OpenRouter fallback
        zai.generate.side_effect = RateLimitError("quota")
        openrouter.generate.side_effect = RuntimeError("unexpected or boom")
        with tool_call_trace() as trace:
            with pytest.raises(RuntimeError, match="unexpected or boom"):
                manager.generate_content("hi", model="~z-ai/glm-latest")
        records = trace.snapshot()
        assert len(records) == 1
        assert records[0].route == "zai-plan->openrouter"
        assert records[0].result == "error"
        assert records[0].error_type == "RuntimeError"
        assert records[0].fallback is True


class TestOrchestratorObservability:
    """Verify cache hits, non-LLM tools, multi-call traces, errors, and privacy hygiene."""

    @pytest.mark.asyncio
    @patch("etzah.manager.OpenRouterProvider")
    async def test_cache_hit_preserves_model_and_logs_cache_route(self, or_cls, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        or_cls.return_value.generate.return_value = LLMResponse(
            content="cached answer", model="openai/gpt-6-sol"
        )
        manager = ModelManager(api_key="fake-or-key")
        tool = _FakeLLMTool(manager, cacheable=True)
        orch = _make_orchestrator(manager, tool)

        out1 = await orch.execute_tool("ask", {"prompt": "repeat me"})
        out2 = await orch.execute_tool("ask", {"prompt": "repeat me"})
        assert out1.success is True and out2.success is True
        assert tool.calls == 1

        entries = extract_tool_calls(caplog)
        assert len(entries) == 2
        assert entries[0]["route"] == "openrouter"
        assert entries[0]["model"] == "openai/gpt-6-sol"
        assert entries[0]["result"] == "ok"

        assert entries[1]["route"] == "cache"
        assert entries[1]["model"] == "openai/gpt-6-sol"
        assert entries[1]["result"] == "ok"

    @pytest.mark.asyncio
    async def test_non_llm_tool_logs_none_route_and_null_model(self, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, _ZeroLLMTool("server_info"))

        out = await orch.execute_tool("server_info", {})
        assert out.success is True

        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["tool"] == "server_info"
        assert entries[0]["model"] is None
        assert entries[0]["route"] == "none"
        assert entries[0]["result"] == "ok"

    @pytest.mark.asyncio
    @patch.dict("os.environ", {"ZAI_CODING_API_KEY": "fake-zai-key"})
    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    async def test_multi_call_tool_across_threads_logs_one_record_with_calls(
        self, or_cls, zai_cls, caplog
    ):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        zai = zai_cls.return_value
        zai.resolve.side_effect = lambda m: "glm-5.3" if "glm" in m else None
        zai.list_error = None
        zai.generate.side_effect = RateLimitError("zai quota")

        def _or_generate(prompt: str, model: str, **kwargs: Any) -> LLMResponse:
            if "glm" in model:
                return LLMResponse(content="glm fallback reply", model="z-ai/glm-5.3")
            return LLMResponse(content="gpt reply", model="openai/gpt-6-sol")

        or_cls.return_value.generate.side_effect = _or_generate
        manager = ModelManager(api_key="fake-or-key")
        debate_tool = _ParallelMultiCallTool(
            manager, ["~openai/gpt-sol-latest", "~z-ai/glm-latest"]
        )
        orch = _make_orchestrator(manager, debate_tool)

        out = await orch.execute_tool("debate", {})
        assert out.success is True

        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        entry = entries[0]
        assert entry["tool"] == "debate"
        assert entry["model"] == "multiple"
        assert entry["route"] == "multiple"
        assert entry["fallback"] is True
        assert entry["result"] == "ok"
        assert isinstance(entry["calls"], list) and len(entry["calls"]) == 2

        by_model = {call["model"]: call for call in entry["calls"]}
        assert by_model["openai/gpt-6-sol"]["route"] == "openrouter"
        assert by_model["openai/gpt-6-sol"]["result"] == "ok"
        assert "fallback" not in by_model["openai/gpt-6-sol"]

        assert by_model["z-ai/glm-5.3"]["route"] == "zai-plan->openrouter"
        assert by_model["z-ai/glm-5.3"]["result"] == "ok"
        assert by_model["z-ai/glm-5.3"]["fallback"] is True

    @pytest.mark.asyncio
    async def test_unknown_tool_and_private_only_validation_errors(self, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(
            manager,
            _ZeroLLMTool("no_priv", accept_private_only=False),
            _ZeroLLMTool("with_priv", accept_private_only=True),
        )

        out1 = await orch.execute_tool("does_not_exist", {})
        assert out1.success is False
        out2 = await orch.execute_tool("no_priv", {"private_only": True})
        assert out2.success is False
        out3 = await orch.execute_tool("with_priv", {"private_only": "yes"})
        assert out3.success is False

        entries = extract_tool_calls(caplog)
        assert len(entries) == 3
        assert (
            entries[0]["tool"],
            entries[0]["route"],
            entries[0]["result"],
            entries[0]["error_type"],
        ) == (
            "does_not_exist",
            "none",
            "error",
            "UnknownTool",
        )
        assert (
            entries[1]["tool"],
            entries[1]["route"],
            entries[1]["result"],
            entries[1]["error_type"],
        ) == (
            "no_priv",
            "none",
            "error",
            "InvalidParameter",
        )
        assert (
            entries[2]["tool"],
            entries[2]["route"],
            entries[2]["result"],
            entries[2]["error_type"],
        ) == (
            "with_priv",
            "none",
            "error",
            "InvalidParameter",
        )

    @pytest.mark.asyncio
    async def test_unhandled_exception_logs_once_and_reraises(self, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, _RaisingTool())

        with pytest.raises(RuntimeError, match="unexpected failure"):
            await orch.execute_tool("boom_tool", {})

        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["tool"] == "boom_tool"
        assert entries[0]["route"] == "none"
        assert entries[0]["result"] == "error"
        assert entries[0]["error_type"] == "RuntimeError"

    @pytest.mark.asyncio
    @patch("etzah.manager.OpenRouterProvider")
    async def test_privacy_and_secret_hygiene(self, or_cls, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        secret_prompt = "TOP_SECRET_PROMPT_VALUE_12345"
        secret_response = "CONFIDENTIAL_RESPONSE_BODY_67890"
        fake_key = "FAKE-NOT-A-REAL-API-KEY-99999"

        or_cls.return_value.generate.return_value = LLMResponse(
            content=secret_response, model="openai/gpt-6-sol"
        )
        manager = ModelManager(api_key=fake_key)
        orch = _make_orchestrator(manager, _FakeLLMTool(manager, cacheable=False))

        out = await orch.execute_tool("ask", {"prompt": secret_prompt})
        assert out.success is True

        raw_lines = [
            rec.getMessage()
            for rec in caplog.records
            if rec.name == OBS_LOGGER and rec.getMessage().startswith("tool_call ")
        ]
        assert len(raw_lines) == 1
        assert secret_prompt not in raw_lines[0]
        assert secret_response not in raw_lines[0]
        assert fake_key not in raw_lines[0]

    @pytest.mark.asyncio
    @patch("etzah.manager.OpenRouterProvider")
    async def test_inherited_private_only_from_manager_surfaces_in_log(self, or_cls, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        or_cls.return_value.generate.return_value = LLMResponse(
            content="private reply", model="openai/gpt-6-sol"
        )
        manager = ModelManager(api_key="fake-or-key")
        # Simulates debug/continue_conversation inheriting private_only=True from a session
        tool = _FakeLLMTool(manager, tool_name="debug", cacheable=False, force_private_only=True)
        orch = _make_orchestrator(manager, tool)

        # parameters intentionally omits private_only
        out = await orch.execute_tool("debug", {"prompt": "session follow-up"})
        assert out.success is True

        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["tool"] == "debug"
        assert entries[0]["private_only"] is True
        assert entries[0]["result"] == "ok"

    @pytest.mark.asyncio
    async def test_non_dict_parameters_return_error_and_log_once(self, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, _FakeLLMTool(manager, tool_name="ask"))

        for bad_params in (None, ["bad"]):
            caplog.clear()
            out = await orch.execute_tool("ask", bad_params)
            assert out.success is False
            assert out.tool_name == "ask"
            assert out.error == "Tool parameters must be an object"

            entries = extract_tool_calls(caplog)
            assert len(entries) == 1
            assert entries[0]["tool"] == "ask"
            assert entries[0]["model"] is None
            assert entries[0]["route"] == "none"
            assert entries[0]["result"] == "error"
            assert entries[0]["error_type"] == "InvalidParameter"

    @pytest.mark.asyncio
    async def test_pre_execute_is_cacheable_exception_logs_once_and_reraises(self, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, _BrokenCacheableTool())

        with pytest.raises(RuntimeError, match="cacheable boom"):
            await orch.execute_tool("broken_cache", {})

        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["tool"] == "broken_cache"
        assert entries[0]["model"] is None
        assert entries[0]["route"] == "none"
        assert entries[0]["result"] == "error"
        assert entries[0]["error_type"] == "RuntimeError"

    @pytest.mark.asyncio
    @patch.dict("os.environ", {"ZAI_CODING_API_KEY": "fake-zai-key"})
    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    async def test_real_debate_tool_end_to_end_logs_one_record_with_three_calls(
        self, or_cls, zai_cls, caplog
    ):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        zai = zai_cls.return_value
        zai.resolve.side_effect = lambda m: "glm-5.3" if "glm" in m else None
        zai.list_error = None
        zai.generate.side_effect = RateLimitError("zai quota")

        def _or_generate(prompt: str, model: str, **kwargs: Any) -> LLMResponse:
            if "glm" in model:
                return LLMResponse(content="glm opening argument", model="z-ai/glm-5.3")
            return LLMResponse(content="gpt argument or synthesis", model="openai/gpt-6-sol")

        or_cls.return_value.generate.side_effect = _or_generate
        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, DebateTool())

        with patch("etzah._server_instance", SimpleNamespace(model_manager=manager)):
            out = await orch.execute_tool(
                "debate",
                {
                    "topic": "Tabs vs spaces",
                    "models": ["~openai/gpt-sol-latest", "~z-ai/glm-latest"],
                    "rounds": 1,
                },
            )

        assert out.success is True
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        entry = entries[0]
        assert entry["tool"] == "debate"
        assert entry["model"] == "multiple"
        assert entry["route"] == "multiple"
        assert entry["fallback"] is True
        assert entry["result"] == "ok"
        assert isinstance(entry["calls"], list) and len(entry["calls"]) == 3

        gpt_calls = [c for c in entry["calls"] if c["model"] == "openai/gpt-6-sol"]
        glm_calls = [c for c in entry["calls"] if c["model"] == "z-ai/glm-5.3"]
        assert len(gpt_calls) == 2
        assert all(c["route"] == "openrouter" and c["result"] == "ok" for c in gpt_calls)
        assert all("fallback" not in c for c in gpt_calls)
        assert len(glm_calls) == 1
        assert glm_calls[0]["route"] == "zai-plan->openrouter"
        assert glm_calls[0]["result"] == "ok"
        assert glm_calls[0]["fallback"] is True

    @pytest.mark.asyncio
    @patch("etzah.manager.OpenRouterProvider")
    async def test_private_only_debate_marks_each_subcall_private_only(self, or_cls, caplog):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)
        or_cls.return_value.generate.side_effect = lambda prompt, model, **kwargs: LLMResponse(
            content="private reply", model=model.lstrip("~")
        )
        manager = ModelManager(api_key="fake-or-key")
        orch = _make_orchestrator(manager, DebateTool())

        with patch("etzah._server_instance", SimpleNamespace(model_manager=manager)):
            out = await orch.execute_tool(
                "debate",
                {
                    "topic": "Private architecture check",
                    "models": ["~openai/gpt-sol-latest", "mistralai/mistral-large-4-0"],
                    "rounds": 1,
                    "private_only": True,
                },
            )

        assert out.success is True
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        entry = entries[0]
        assert entry["tool"] == "debate"
        assert entry["private_only"] is True
        # 2 debaters x 1 round + 1 synthesis
        assert isinstance(entry["calls"], list) and len(entry["calls"]) == 3
        assert all(call.get("private_only") is True for call in entry["calls"])

    @pytest.mark.asyncio
    @patch("etzah.manager.OpenRouterProvider")
    async def test_multi_call_error_type_on_all_failed_and_omitted_on_partial_success(
        self, or_cls, caplog
    ):
        caplog.set_level(logging.INFO, logger=OBS_LOGGER)

        class _FaultTolerantMultiCallTool(MCPTool):
            def __init__(self, mgr: ModelManager, models: list[str]):
                self._mgr = mgr
                self._models = models

            @property
            def name(self) -> str:
                return "multi_check"

            @property
            def description(self) -> str:
                return "Fault-tolerant multi-call tool"

            @property
            def input_schema(self) -> dict[str, Any]:
                return {"type": "object", "properties": {}}

            async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
                outputs: list[str] = []
                for model_id in self._models:
                    try:
                        text, _ = self._mgr.generate_content("hi", model=model_id)
                        outputs.append(text)
                    except LLMProviderError:
                        continue
                if outputs:
                    return ToolOutput(success=True, result="\n".join(outputs))
                return ToolOutput(success=False, error="all models failed")

        manager = ModelManager(api_key="fake-or-key")
        tool = _FaultTolerantMultiCallTool(
            manager, ["~openai/gpt-sol-latest", "mistralai/mistral-large-4-0"]
        )
        orch = _make_orchestrator(manager, tool)

        or_cls.return_value.generate.side_effect = [
            RateLimitError("rate limited"),
            LLMProviderError("server error", provider="openrouter"),
        ]
        out_all_fail = await orch.execute_tool("multi_check", {})
        assert out_all_fail.success is False
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["result"] == "error"
        assert entries[0]["error_type"] == "multiple"

        caplog.clear()
        or_cls.return_value.generate.side_effect = [
            RateLimitError("rate limited"),
            LLMResponse(content="ok reply", model="mistralai/mistral-large-4-0"),
        ]
        out_partial = await orch.execute_tool("multi_check", {})
        assert out_partial.success is True
        entries = extract_tool_calls(caplog)
        assert len(entries) == 1
        assert entries[0]["result"] == "ok"
        assert "error_type" not in entries[0]
        assert any(c.get("error_type") == "RateLimitError" for c in entries[0]["calls"])
