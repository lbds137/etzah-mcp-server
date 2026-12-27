"""Base classes for LLM providers."""

import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

# Variables the OpenAI SDK reads when a client is built and sends on with every
# request: as OpenAI-Organization / OpenAI-Project headers, as arbitrary extra
# headers, or as a second credential. They are meant for api.openai.com; an
# OpenRouter or Z.ai client must not carry them.
SDK_ENV_NAMES = (
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ADMIN_KEY",
)


@contextmanager
def sdk_env_hidden() -> Iterator[None]:
    """Build an SDK client inside this block so it picks up none of SDK_ENV_NAMES.

    Passing organization=None and project=None is not enough: the SDK treats
    None as "not given" and reads the environment. The variables are put back
    afterwards; they belong to the user and other programs may need them.
    """
    hidden = {name: os.environ.pop(name) for name in SDK_ENV_NAMES if name in os.environ}
    try:
        yield
    finally:
        os.environ.update(hidden)


@dataclass
class LLMResponse:
    """Response from an LLM provider."""

    content: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Why the model stopped, when the provider says: "length" means the reply
    # hit the output limit and is incomplete
    finish_reason: str | None = None


@dataclass
class ModelInfo:
    """Information about an available model."""

    id: str
    name: str
    provider: str
    context_length: int = 0
    pricing: dict[str, float] = field(default_factory=dict)
    capabilities: list[str] = field(default_factory=list)
    is_free: bool = False

    @classmethod
    def from_openrouter(cls, data: dict[str, Any]) -> "ModelInfo":
        """Create ModelInfo from OpenRouter API response."""
        model_id = data.get("id", "")
        # Extract provider from model ID (e.g., "z-ai/glm-5.3" -> "z-ai"), dropping the
        # "~" that marks OpenRouter's floating aliases ("~z-ai/glm-latest")
        provider = model_id.split("/")[0].lstrip("~") if "/" in model_id else "unknown"

        # Check if it's a free model (ends with ":free")
        is_free = model_id.endswith(":free")

        # Extract capabilities from architecture or description
        capabilities = []
        arch = data.get("architecture", {})
        if arch.get("modality") == "text+image->text":
            capabilities.append("vision")
        if "function" in str(data.get("description", "")).lower():
            capabilities.append("function_calling")
        if "code" in str(data.get("description", "")).lower():
            capabilities.append("code")

        return cls(
            id=model_id,
            name=data.get("name", model_id),
            provider=provider,
            context_length=data.get("context_length", 0),
            pricing={
                "prompt": data.get("pricing", {}).get("prompt", 0),
                "completion": data.get("pricing", {}).get("completion", 0),
            },
            capabilities=capabilities,
            is_free=is_free,
        )


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the provider name."""
        ...

    @abstractmethod
    def generate(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response from the LLM.

        Args:
            prompt: The prompt to send to the model.
            model: The model to use. If None, uses the default model.
            temperature: Sampling temperature (0.0-2.0).
            max_tokens: Maximum tokens to generate.
            **kwargs: Additional provider-specific parameters.

        Returns:
            LLMResponse containing the generated content and metadata.

        Raises:
            LLMProviderError: If the generation fails.
        """
        ...

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """List available models from this provider.

        Returns:
            List of ModelInfo objects describing available models.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is available and configured.

        Returns:
            True if the provider can be used, False otherwise.
        """
        ...


class LLMProviderError(Exception):
    """Base exception for LLM provider errors."""

    def __init__(
        self,
        message: str,
        provider: str = "",
        model: str = "",
        is_retryable: bool = False,
    ):
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.is_retryable = is_retryable


class RateLimitError(LLMProviderError):
    """Raised when rate limited by the provider."""

    def __init__(self, message: str, provider: str = "", model: str = ""):
        super().__init__(message, provider, model, is_retryable=True)


class ProviderTimeoutError(LLMProviderError):
    """Raised when a provider gave no complete reply in time.

    The call may have run, and been billed, upstream: it is never retried
    and never sent on to a paid fallback automatically.
    """

    def __init__(self, message: str, provider: str = "", model: str = ""):
        super().__init__(message, provider, model, is_retryable=True)


class AuthenticationError(LLMProviderError):
    """Raised when authentication fails."""

    def __init__(self, message: str, provider: str = "", model: str = ""):
        super().__init__(message, provider, model, is_retryable=False)


class ModelNotFoundError(LLMProviderError):
    """Raised when the requested model is not found."""

    def __init__(self, message: str, provider: str = "", model: str = ""):
        super().__init__(message, provider, model, is_retryable=False)
