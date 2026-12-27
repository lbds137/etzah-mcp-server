"""Tool for listing available LLM models."""

import logging
import math
from typing import Any

from .base import MCPTool, ToolOutput, get_model_manager

logger = logging.getLogger(__name__)


def _per_million(per_token: Any) -> str | None:
    """Dollars per 1M tokens from OpenRouter's dollars per token, or None.

    None for a missing, unparseable, zero or negative value: no price is better
    than a wrong one. Four significant digits ($0.075, $3, $1,250).
    """
    if isinstance(per_token, bool) or not isinstance(per_token, int | float | str):
        return None
    try:
        price = float(per_token) * 1_000_000
    except ValueError:
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    decimals = max(0, 3 - math.floor(math.log10(price)))
    text = f"{price:,.{decimals}f}"
    return "$" + (text.rstrip("0").rstrip(".") if decimals else text)


def _price_note(pricing: Any) -> str:
    """' - $3 in / $15 out per 1M tokens', or '' when the data has no price."""
    if not isinstance(pricing, dict):
        return ""
    sides = [
        (_per_million(pricing.get("prompt")), "in"),
        (_per_million(pricing.get("completion")), "out"),
    ]
    shown = [f"{price} {side}" for price, side in sides if price]
    return f" - {' / '.join(shown)} per 1M tokens" if shown else ""


class ListModelsTool(MCPTool):
    """Tool for listing available models from OpenRouter."""

    @property
    def name(self) -> str:
        return "list_models"

    @property
    def description(self) -> str:
        return (
            "List available LLM models with optional filtering by provider, "
            "capability, or free tier. Returns model IDs, context lengths, capabilities, "
            "and the price per 1M tokens where known."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "description": (
                        "Filter by provider (e.g., 'google', 'openai', 'deepseek', "
                        "'z-ai', 'moonshotai')"
                    ),
                },
                "capability": {
                    "type": "string",
                    "description": (
                        "Filter by capability (e.g., 'vision', 'code', 'function_calling')"
                    ),
                },
                "free_only": {
                    "type": "boolean",
                    "description": "Only show free tier models",
                    "default": False,
                },
                "search": {
                    "type": "string",
                    "description": "Search models by name or ID",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Maximum number of models to return",
                    "default": 20,
                },
            },
            "required": [],
        }

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        """Execute the tool."""
        try:
            # Get parameters
            provider = parameters.get("provider")
            capability = parameters.get("capability")
            free_only = parameters.get("free_only", False)
            search = parameters.get("search")
            limit = parameters.get("limit")
            if limit is None:
                limit = 20
            # 0 or null used to mean "no limit": the whole catalogue, hundreds of lines
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                return ToolOutput(success=False, error="limit must be a positive integer")

            manager = get_model_manager()
            if not manager:
                return ToolOutput(success=False, error="Model manager not available")

            # Get models from manager
            if hasattr(manager, "list_models"):
                models = manager.list_models()
            else:
                return ToolOutput(
                    success=False,
                    error="Manager does not support listing models",
                )

            # Apply filters
            from ..discovery.model_filter import ModelFilter

            filtered = ModelFilter.apply_filters(
                models,
                provider=provider,
                capability=capability,
                free_only=free_only,
                search=search,
                limit=limit,
            )

            # Format output
            if not filtered:
                return ToolOutput(
                    success=True,
                    result="No models found matching the criteria.",
                )

            # Import model registry for enhanced metadata
            has_registry = False
            try:
                from ..discovery.model_registry import get_model_metadata

                has_registry = True
            except ImportError:
                pass

            result_lines = [f"📋 Found {len(filtered)} models:\n"]

            for model in filtered:
                # Format context length nicely
                ctx = model.context_length
                if ctx >= 1_000_000:
                    ctx_str = f"{ctx // 1_000_000}M"
                elif ctx >= 1_000:
                    ctx_str = f"{ctx // 1_000}K"
                else:
                    ctx_str = str(ctx)

                # Build model line
                line = f"• {model.id}"

                # Add model class from registry if available
                if has_registry:
                    metadata = get_model_metadata(model.id)
                    if metadata:
                        line += f" [{metadata.model_class.value.upper()}]"

                if model.is_free:
                    line += " [FREE]"
                line += f" - {ctx_str} context"

                if model.capabilities:
                    caps = ", ".join(model.capabilities)
                    line += f" ({caps})"

                line += _price_note(model.pricing)

                result_lines.append(line)

            # Add legend
            result_lines.extend(
                [
                    "",
                    "Legend: [FLASH] Fast/cheap | [PRO] Balanced | [DEEP] Max quality",
                    "Use `recommend_model` for task-specific guidance.",
                ]
            )

            return ToolOutput(success=True, result="\n".join(result_lines))

        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return ToolOutput(success=False, error=f"Error: {str(e)}")
