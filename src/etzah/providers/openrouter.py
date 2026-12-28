"""OpenRouter LLM provider implementation."""

import logging
import os
import time
from typing import Any

import httpx
from openai import APIConnectionError, APITimeoutError, OpenAI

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
    mentions_timeout,
    sdk_env_hidden,
    text_says_timeout,
)

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
FAILED_FETCH_RETRY_SECONDS = 300.0
# One retry, after a short pause, for a transient error that is not a timeout.
# The SDK's own retries are off: they would also resend a timed-out call.
OPENROUTER_RETRIES = 1
OPENROUTER_RETRY_DELAY_SECONDS = 1.0


class OpenRouterProvider(LLMProvider):
    """LLM provider using OpenRouter API."""

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str = "~openai/gpt-sol-latest",
        timeout: float = 600.0,
        app_name: str = "etzah-mcp-server",
        cache_ttl: float | None = None,
    ):
        """Initialize the OpenRouter provider.

        Args:
            api_key: OpenRouter API key. If None, reads from OPENROUTER_API_KEY env var.
            default_model: Default model to use for generation.
            timeout: Request timeout in seconds.
            app_name: Application name for OpenRouter headers: the repository's
                name, which also ends the HTTP-Referer URL.
            cache_ttl: How long to trust the model list, in seconds. If None,
                reads ETZAH_CACHE_TTL (default 1 hour).
        """
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.default_model = default_model
        self.timeout = timeout
        self.app_name = app_name
        self._client: OpenAI | None = None
        self.cache_ttl = (
            cache_ttl
            if cache_ttl is not None
            else env_number("ETZAH_CACHE_TTL", 3600, allow_zero=True)
        )
        self._models_cache: list[ModelInfo] | None = None
        self._next_fetch: float = 0.0

    @property
    def name(self) -> str:
        """Return the provider name."""
        return "openrouter"

    @property
    def client(self) -> OpenAI:
        """Get or create the OpenAI client configured for OpenRouter."""
        if self._client is None:
            if not self.api_key:
                raise AuthenticationError(
                    "OpenRouter API key not configured. "
                    "Set OPENROUTER_API_KEY environment variable.",
                    provider=self.name,
                )
            with sdk_env_hidden():
                self._client = OpenAI(
                    base_url=OPENROUTER_BASE_URL,
                    api_key=self.api_key,
                    organization=None,
                    project=None,
                    timeout=self.timeout,
                    max_retries=0,
                    http_client=abortable_http_client(),
                    default_headers={
                        "HTTP-Referer": f"https://github.com/lbds137/{self.app_name}",
                        "X-Title": self.app_name,
                    },
                )
        return self._client

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response using OpenRouter.

        Args:
            prompt: The prompt to send to the model.
            model: The model to use. If None, uses the default model.
            temperature: Sampling temperature (0.0-2.0).
            max_tokens: Maximum tokens to generate.
            **kwargs: Additional parameters passed to the API.

        Returns:
            LLMResponse containing the generated content and metadata.

        Raises:
            LLMProviderError: If the generation fails.
        """
        model_id = model or self.default_model
        logger.info(f"Generating with OpenRouter model: {model_id}")

        try:
            response = run_model_call(
                self.name,
                model_id,
                lambda: self._create(
                    model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                ),
            )

            if not response.choices:
                # OpenRouter can answer 200 with an error body and no choices
                raise LLMProviderError(
                    "malformed reply: no choices", provider=self.name, model=model_id
                )
            choice = response.choices[0]
            content = choice.message.content or ""
            finish_reason = choice.finish_reason if isinstance(choice.finish_reason, str) else None
            if not content.strip():
                limit_note = " (cut off at the output limit)" if finish_reason == "length" else ""
                raise LLMProviderError(
                    f"empty reply from the model{limit_note}", provider=self.name, model=model_id
                )
            usage = {}
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

            # OpenRouter reports the model that actually ran, which differs from
            # the request when the request names a "~" alias
            served_model = response.model or model_id
            logger.info(f"OpenRouter response received from {served_model}")
            return LLMResponse(
                content=content,
                model=served_model,
                usage=usage,
                metadata={"id": response.id, "created": response.created},
                finish_reason=finish_reason,
            )

        except LLMProviderError:
            raise
        except Exception as e:
            raise self._classify_error(e, model_id) from e

    def _create(self, model_id: str, **request: Any) -> Any:
        """Send one chat request, trying once more after a transient error.

        A timeout is never retried: the first attempt may already have run,
        and been billed, upstream.
        """
        attempt = 0
        while True:
            try:
                return self.client.chat.completions.create(model=model_id, **request)
            except LLMProviderError:
                # Our own error (no key configured): nothing was sent
                raise
            except Exception as e:
                error = self._classify_error(e, model_id)
                if attempt >= OPENROUTER_RETRIES or not self._is_transient(e, error):
                    raise error from e
            attempt += 1
            logger.warning(f"OpenRouter call failed, retrying once: {error}")
            time.sleep(OPENROUTER_RETRY_DELAY_SECONDS)

    @staticmethod
    def _is_transient(error: Exception, classified: LLMProviderError) -> bool:
        """Whether to send again: after a 409, 429, 5xx or dropped connection.

        Not after a 5xx that stands for a timeout, by its number (504,
        Cloudflare's 524) or its text: the call may have run upstream.
        """
        if isinstance(classified, ProviderTimeoutError):
            return False
        status = getattr(error, "status_code", None)
        if isinstance(status, int):
            if status in (504, 524) or (status >= 500 and mentions_timeout(str(error))):
                return False
            return status in (409, 429) or status >= 500
        return isinstance(error, APIConnectionError)

    def _classify_error(self, error: Exception, model_id: str) -> LLMProviderError:
        """Map an API error to a provider error, by HTTP status when there is one."""
        # The error of a call that a cancel cut short: no retry, no fallback, no log line
        check_cancelled()
        if isinstance(error, LLMProviderError):
            return error
        error_msg = str(error)
        logger.error(f"OpenRouter error: {error_msg}")
        status = getattr(error, "status_code", None)

        if status == 429 or (status is None and "rate limit" in error_msg.lower()):
            return RateLimitError(error_msg, provider=self.name, model=model_id)
        if status in (401, 403):
            return AuthenticationError(error_msg, provider=self.name, model=model_id)
        if status == 404:
            return ModelNotFoundError(error_msg, provider=self.name, model=model_id)
        if isinstance(error, APITimeoutError) or text_says_timeout(status, error_msg):
            return ProviderTimeoutError(error_msg, provider=self.name, model=model_id)
        return LLMProviderError(error_msg, provider=self.name, model=model_id)

    def list_models(self, force_refresh: bool = False) -> list[ModelInfo]:
        """List available models from OpenRouter, refreshed once per cache TTL.

        Args:
            force_refresh: If True, bypass the cache and fetch fresh data.

        Returns:
            List of ModelInfo objects describing available models.

        Raises:
            LLMProviderError: If the list can't be fetched and none was fetched
                before. With an earlier list on hand, that list is returned.
        """
        if self._models_cache is not None and not force_refresh and time.time() < self._next_fetch:
            return self._models_cache

        logger.info("Fetching models from OpenRouter")
        try:
            response = run_abortable(
                lambda: httpx.get(
                    OPENROUTER_MODELS_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=30.0,
                )
            )
            response.raise_for_status()
            data = response.json()
            models = [ModelInfo.from_openrouter(m) for m in data.get("data", [])]
        except Exception as e:
            logger.error(f"Failed to fetch models from OpenRouter: {e}")
            if self._models_cache is None:
                raise LLMProviderError(
                    f"Could not fetch the OpenRouter model list: {e}", provider=self.name
                ) from e
            # Keep serving the last list, and try again in a few minutes
            self._next_fetch = time.time() + FAILED_FETCH_RETRY_SECONDS
            return self._models_cache

        self._models_cache = models
        self._next_fetch = time.time() + self.cache_ttl
        logger.info(f"Fetched {len(models)} models from OpenRouter")
        return models

    def is_available(self) -> bool:
        """Check if the OpenRouter provider is available.

        Returns:
            True if the API key is configured, False otherwise.
        """
        return bool(self.api_key)

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        """Get information about a specific model.

        Args:
            model_id: The model ID to look up.

        Returns:
            ModelInfo for the model, or None if not found or the list is unavailable.
        """
        try:
            models = self.list_models()
        except LLMProviderError:
            return None
        for model in models:
            if model.id == model_id:
                return model
        return None
