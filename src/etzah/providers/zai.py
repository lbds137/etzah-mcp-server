"""Z.ai coding-plan provider for Etzah MCP server.

GLM calls sent here draw on the flat-rate coding plan's quota instead of
per-token billing. The API is OpenAI-compatible but takes bare model IDs
("glm-5.3", not OpenRouter's "z-ai/glm-5.3").
"""

import logging
import os
import re
import time
from typing import Any

import httpx
from openai import APITimeoutError, OpenAI

from ..cancellation import (
    abortable_http_client,
    check_cancelled,
    run_abortable,
    run_model_call,
)
from .base import (
    AuthenticationError,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    ModelInfo,
    ModelNotFoundError,
    ProviderTimeoutError,
    RateLimitError,
    env_number,
    sdk_env_hidden,
    text_says_timeout,
)

logger = logging.getLogger(__name__)

ZAI_CODING_BASE_URL = "https://api.z.ai/api/coding/paas/v4"
ZAI_MODEL_PREFIX = "z-ai/"
ZAI_MODELS_TIMEOUT_SECONDS = 10.0
ZAI_FAILED_FETCH_RETRY_SECONDS = 300.0

# OpenRouter's floating GLM aliases, resolved against Z.ai's own model list:
# the newest plain version, and the newest -flash variant
ZAI_ALIAS_PATTERNS = {
    "~z-ai/glm-latest": re.compile(r"^glm-\d+(\.\d+)?$"),
    "~z-ai/glm-flash-latest": re.compile(r"^glm-\d+(\.\d+)?-flash$"),
}

# Business codes Z.ai sends in error bodies. The 429 codes come from Z.ai's
# client tooling, as recorded by Tzurot; its docs don't list them.
ZAI_QUOTA_CODES = {"1308", "1310", "1316", "1317", "1318", "1319", "1320", "1321"}
ZAI_BUSY_CODES = {"1302", "1305", "1313"}
ZAI_ACCOUNT_CODES = {"1113", "1309"}
ZAI_MODEL_NOT_FOUND_CODES = {"1211", "1214"}
ZAI_CODE_PATTERN = re.compile(r"""['"]code['"]\s*:\s*['"]?(\d{4})(?!\d)""")


def _release_order(model: dict[str, Any]) -> tuple[float, str]:
    """Sort key for newest-first alias resolution; a missing date sorts oldest."""
    created = model.get("created")
    return (created if isinstance(created, (int, float)) else 0, model["id"])


class ZaiCodingProvider(LLMProvider):
    """Provider for GLM models on the Z.ai coding plan."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 180.0,
        cache_ttl: float | None = None,
    ):
        """Initialize the provider.

        Args:
            api_key: Z.ai coding-plan key. If None, reads ZAI_CODING_API_KEY.
            timeout: Both the SDK's per-read timeout and the overall deadline
                for one streamed reply, in seconds. The deadline is checked as
                each chunk arrives, so a silent server is bounded by the
                per-read timeout instead. GLM reasoning can run past a minute,
                and one rate-limited attempt can take nearly two.
            cache_ttl: How long to trust Z.ai's model list, in seconds. If None,
                reads ETZAH_CACHE_TTL (default 1 hour).
        """
        self.api_key = api_key or os.getenv("ZAI_CODING_API_KEY")
        self.timeout = timeout
        self.cache_ttl = (
            cache_ttl
            if cache_ttl is not None
            else env_number("ETZAH_CACHE_TTL", 3600, allow_zero=True)
        )
        self._client: OpenAI | None = None
        self._models: list[dict[str, Any]] = []
        self._next_fetch: float = 0.0
        # Why the last model-list fetch failed, or None after a success
        self.list_error: str | None = None

    @property
    def name(self) -> str:
        """Return the provider name."""
        return "zai-coding"

    @property
    def client(self) -> OpenAI:
        """Get or create the OpenAI client configured for the coding plan."""
        if self._client is None:
            if not self.api_key:
                raise AuthenticationError(
                    "Z.ai coding-plan key not configured. Set ZAI_CODING_API_KEY.",
                    provider=self.name,
                )
            # One attempt only: on failure the manager falls back to OpenRouter,
            # except after a timeout
            with sdk_env_hidden():
                self._client = OpenAI(
                    base_url=ZAI_CODING_BASE_URL,
                    api_key=self.api_key,
                    organization=None,
                    project=None,
                    timeout=self.timeout,
                    max_retries=0,
                    http_client=abortable_http_client(),
                )
        return self._client

    def _model_list(self) -> list[dict[str, Any]]:
        """Z.ai's model list, refreshed once per cache TTL.

        A failed fetch keeps the previous list (empty on first failure, which
        routes nothing to Z.ai) and retries after a few minutes.
        """
        if time.time() < self._next_fetch:
            return self._models
        try:
            response = run_abortable(
                lambda: httpx.get(
                    f"{ZAI_CODING_BASE_URL}/models",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=ZAI_MODELS_TIMEOUT_SECONDS,
                )
            )
            response.raise_for_status()
            self._models = self._parse_model_list(response.json())
            self._next_fetch = time.time() + self.cache_ttl
            self.list_error = None
        except httpx.HTTPStatusError as e:
            self._list_failed(f"model list returned HTTP {e.response.status_code}", e)
        except httpx.HTTPError as e:
            self._list_failed(f"model list unreachable ({type(e).__name__})", e)
        except ValueError as e:
            # Bad JSON, or a body with no usable model entries
            self._list_failed(f"model list unreadable ({e})", e)
        return self._models

    @staticmethod
    def _parse_model_list(payload: Any) -> list[dict[str, Any]]:
        """The usable entries of a /models body.

        Raises:
            ValueError: If the body lists no models, so an error envelope or a
                lapsed plan is reported rather than cached as "carries nothing".
        """
        data = payload.get("data") if isinstance(payload, dict) else None
        models = []
        if isinstance(data, list):
            models = [m for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)]
        if not models:
            raise ValueError("no models listed")
        return models

    def _list_failed(self, reason: str, error: Exception) -> None:
        """Record a failed model-list fetch and back off before retrying."""
        logger.warning(f"Could not list Z.ai models: {error}")
        self.list_error = reason
        self._next_fetch = time.time() + ZAI_FAILED_FETCH_RETRY_SECONDS

    @staticmethod
    def is_candidate(model_id: str) -> bool:
        """Whether model_id names a GLM model the plan might carry."""
        lowered = model_id.lower()
        if ":" in lowered:
            return False
        return (
            lowered in ZAI_ALIAS_PATTERNS
            or lowered.startswith(ZAI_MODEL_PREFIX)
            or lowered.startswith("glm-")
        )

    def resolve(self, model_id: str) -> str | None:
        """Return the bare Z.ai ID that serves model_id on the plan.

        Args:
            model_id: A requested model: a "~z-ai/..." alias, a "z-ai/..." ID,
                or a bare "glm-..." ID.

        Returns:
            The bare ID if the plan carries the model, or None to leave the
            request on OpenRouter (including ":free" and ":batch" routes).
        """
        if not self.is_candidate(model_id):
            return None

        lowered = model_id.lower()
        if lowered in ZAI_ALIAS_PATTERNS:
            pattern = ZAI_ALIAS_PATTERNS[lowered]
            candidates = [m for m in self._model_list() if pattern.match(m["id"])]
            if not candidates:
                return None
            newest = max(candidates, key=_release_order)
            return str(newest["id"])

        bare = lowered.removeprefix(ZAI_MODEL_PREFIX)
        for model in self._model_list():
            if model["id"].lower() == bare:
                return str(model["id"])
        return None

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response on the coding plan.

        Args:
            prompt: The prompt to send to the model.
            model: Bare Z.ai model ID, as returned by resolve().
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            **kwargs: Additional parameters for the API.

        Returns:
            LLMResponse whose model is the served model, in "z-ai/..." form.

        Raises:
            LLMProviderError: If the generation fails.
        """
        if not model:
            raise ModelNotFoundError("No Z.ai model given", provider=self.name)

        logger.info(f"Generating with Z.ai coding plan model: {model}")
        return run_model_call(
            self.name,
            model,
            lambda: self._stream_reply(prompt, model, temperature, max_tokens, **kwargs),
        )

    def _stream_reply(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_tokens: int | None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send one chat request and collect its streamed reply."""
        reply_id: str | None = None
        created: int | None = None
        served_model: str | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        usage_obj: Any = None
        saw_choices = False
        start = time.monotonic()
        # This provider always streams; drop any caller-supplied values so they
        # don't collide with the ones we set explicitly below.
        kwargs.pop("stream", None)
        kwargs.pop("stream_options", None)
        try:
            # Z.ai's coding endpoint drops a non-streamed call at 60 s; streaming
            # keeps bytes flowing so a longer reply survives.
            with self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": True},
                **kwargs,
            ) as stream:
                for chunk in stream:
                    if time.monotonic() - start > self.timeout:
                        raise ProviderTimeoutError(
                            f"no complete reply within {self.timeout:.0f} s",
                            provider=self.name,
                            model=model,
                        )
                    if reply_id is None and chunk.id is not None:
                        reply_id = chunk.id
                    if created is None and chunk.created is not None:
                        created = chunk.created
                    if served_model is None and chunk.model is not None:
                        served_model = chunk.model
                    if chunk.usage is not None:
                        usage_obj = chunk.usage
                    if chunk.choices:
                        saw_choices = True
                        delta = chunk.choices[0].delta
                        content_parts.append(delta.content or "")
                        reasoning_parts.append(getattr(delta, "reasoning_content", None) or "")
                        if chunk.choices[0].finish_reason is not None:
                            finish_reason = chunk.choices[0].finish_reason
        except AuthenticationError:
            raise
        except LLMProviderError:
            raise
        except Exception as e:
            raise self._classify_error(e, model) from e

        if not saw_choices:
            # No chunk ever carried a choice: a malformed reply should fall back
            # like any failure
            raise LLMProviderError(
                "malformed reply: no choices in the stream", provider=self.name, model=model
            )

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)

        if not content.strip():
            if finish_reason == "length":
                # The token limit hit mid-reasoning; the reasoning isn't an answer
                raise LLMProviderError(
                    "reply cut off before the answer (max_tokens)",
                    provider=self.name,
                    model=model,
                )
            # GLM sometimes returns the whole reply in the reasoning channel
            content = reasoning
            if not content.strip():
                raise LLMProviderError(
                    "empty reply from the model", provider=self.name, model=model
                )

        usage = {}
        if usage_obj:
            usage = {
                "prompt_tokens": usage_obj.prompt_tokens,
                "completion_tokens": usage_obj.completion_tokens,
                "total_tokens": usage_obj.total_tokens,
            }

        served = served_model or model
        if not served.startswith(ZAI_MODEL_PREFIX):
            served = f"{ZAI_MODEL_PREFIX}{served}"
        return LLMResponse(
            content=content,
            model=served,
            usage=usage,
            metadata={"id": reply_id, "created": created, "route": self.name},
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        )

    def _classify_error(self, error: Exception, model: str) -> LLMProviderError:
        """Map a Z.ai API error to a provider error with a short message."""
        # The error of a call that a cancel cut short: no retry, no fallback, no log line
        check_cancelled()
        raw = str(error)
        logger.warning(f"Z.ai error for {model}: {raw}")
        status = getattr(error, "status_code", None)
        match = ZAI_CODE_PATTERN.search(raw)
        code = match.group(1) if match else None
        if code is None:
            # A mid-stream SSE error (openai._streaming) has no status_code and
            # str(error) is only the message; the business code is on .code.
            attr_code = getattr(error, "code", None)
            if isinstance(attr_code, str) and re.fullmatch(r"\d{4}", attr_code):
                code = attr_code
        suffix = f" (Z.ai code {code})" if code else ""

        if code in ZAI_ACCOUNT_CODES or status in (401, 403):
            return AuthenticationError(f"account or key problem{suffix}", self.name, model)
        if code in ZAI_MODEL_NOT_FOUND_CODES or status == 404:
            return ModelNotFoundError(f"model not on the plan{suffix}", self.name, model)
        if code in ZAI_QUOTA_CODES:
            return RateLimitError(f"quota window exhausted{suffix}", self.name, model)
        if code in ZAI_BUSY_CODES or status == 429:
            return RateLimitError(f"busy or rate limited{suffix}", self.name, model)
        if isinstance(error, APITimeoutError) or text_says_timeout(status, raw):
            return ProviderTimeoutError(raw, provider=self.name, model=model)
        return LLMProviderError(raw, provider=self.name, model=model)

    def list_models(self) -> list[ModelInfo]:
        """List the plan's models."""
        return [
            ModelInfo(id=f"{ZAI_MODEL_PREFIX}{m['id']}", name=m["id"], provider="z-ai")
            for m in self._model_list()
        ]

    def is_available(self) -> bool:
        """Check if the provider is configured."""
        return bool(self.api_key)
