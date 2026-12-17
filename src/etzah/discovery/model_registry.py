"""Curated model registry with task-specific recommendations.

This module provides curated metadata about models to help users choose
the right model for their task. OpenRouter listings were refreshed in
December 2026; rating provenance is described in the comment above the
registry and in the comments on the ranked lists.

Anthropic models are deliberately absent: the caller is Claude Code, which
can spawn its own Claude review agents, so etzah is for perspectives from
other model families. They remain usable through an explicit `model` override.

The registry uses a "T-shirt sizing" system:
- flash: Fast, cost-effective, good for simple tasks
- pro: Balanced quality/cost, good for most tasks
- deep: Maximum quality, complex reasoning, long context
"""

from dataclasses import dataclass, field
from enum import StrEnum


class ModelClass(StrEnum):
    """Model class/tier for quick selection."""

    FLASH = "flash"  # Fast, cheap, good for simple tasks
    PRO = "pro"  # Balanced, good for most tasks
    DEEP = "deep"  # Maximum quality, complex reasoning


class TaskType(StrEnum):
    """Task types for model recommendations."""

    CODING = "coding"
    CODE_REVIEW = "code_review"
    REASONING = "reasoning"
    CREATIVE = "creative"
    VISION = "vision"
    LONG_CONTEXT = "long_context"
    GENERAL = "general"


@dataclass
class ModelMetadata:
    """Curated metadata for a model."""

    model_class: ModelClass
    # Tokens most providers serve: the median over OpenRouter's /endpoints
    # listing, not the headline context_length (the largest any host serves)
    context_window: int = 0
    strengths: dict[str, str] = field(default_factory=dict)  # TaskType -> S/A/B/C rating
    description: str = ""
    notes: str = ""
    recommended_for: list[str] = field(default_factory=list)


# Curated model registry, refreshed 2026-12-13.
#
# Keys are OpenRouter's floating "~vendor/family-latest" aliases where one
# exists, so a vendor's next release is picked up without editing this file.
# The comment beside each alias names the model it resolved to on 2026-12-13,
# and claims about a specific release name that release, so a claim that an
# alias has moved past reads as dated rather than wrong. Prices stay out of
# alias entries: list_models shows live pricing.
# Families without an alias (Qwen, MiniMax, Mistral) are pinned and go stale,
# as do the :free IDs; `python scripts/check_models.py` finds dead IDs.
# Gemini is pinned by choice: the owner's ruling is Gemini 4 only, and
# Google's Pro/Flash aliases don't name a generation (test_google_models_are_gemini_4).
#
# Ratings follow published benchmarks where they exist (sources are noted on
# TASK_RECOMMENDATIONS). Most of these models are too new for independent
# leaderboards, so the other ratings rest on what OpenRouter lists (context
# window, input modalities) and on the vendor's own tiering. A model's headline
# context_length on OpenRouter is the largest window any one provider serves
# (GLM-5.3 shows 1.3M because of one host; Z.ai serves 1M), so windows here
# come from the per-provider /endpoints listing (measured 2026-12-13;
# `make check-models` reports drift).
MODEL_REGISTRY: dict[str, ModelMetadata] = {
    # === OpenAI ===
    "~openai/gpt-astra-latest": ModelMetadata(  # gpt-6.3-astra
        model_class=ModelClass.DEEP,
        context_window=1_050_000,
        strengths={
            TaskType.CODING: "S",
            TaskType.CODE_REVIEW: "A",
            TaskType.REASONING: "S",
            TaskType.VISION: "A",
            TaskType.LONG_CONTEXT: "A",
            TaskType.GENERAL: "A",
        },
        description="OpenAI flagship for long-horizon engineering and research",
        notes="GPT-6 Astra's 96.1% GPQA Diamond is vendor-reported",
        recommended_for=["complex_reasoning", "deep_research", "coding"],
    ),
    "~openai/gpt-sol-latest": ModelMetadata(  # gpt-6.2-sol
        model_class=ModelClass.PRO,
        context_window=1_050_000,
        strengths={
            TaskType.CODING: "A",
            TaskType.CODE_REVIEW: "A",
            TaskType.REASONING: "A",
            TaskType.CREATIVE: "A",
            TaskType.VISION: "A",
            TaskType.LONG_CONTEXT: "A",
            TaskType.GENERAL: "A",
        },
        description="OpenAI's cost-efficient high end",
        notes="Etzah's default model; GPT-6 Sol scores 57 on the Coding Agent Index",
        recommended_for=["code_review", "second_opinion", "general"],
    ),
    "~openai/gpt-luna-latest": ModelMetadata(  # gpt-6-luna
        model_class=ModelClass.FLASH,
        context_window=1_050_000,
        strengths={
            TaskType.CODING: "B",
            TaskType.REASONING: "B",
            TaskType.GENERAL: "B",
        },
        description="OpenAI's fast, low-cost tier",
        recommended_for=["quick_tasks", "summaries", "classification"],
    ),
    # === Google (pinned: Gemini 4 only) ===
    "google/gemini-4-carbon": ModelMetadata(
        model_class=ModelClass.DEEP,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "A",
            TaskType.REASONING: "S",
            TaskType.CREATIVE: "A",
            TaskType.VISION: "S",
            TaskType.LONG_CONTEXT: "S",
            TaskType.GENERAL: "A",
        },
        description="Google's Gemini 4 frontier tier; takes text, image, video and audio",
        notes=(
            "$4/$20 per 1M (OpenRouter, 2026-12-06); not yet scored on GPQA Diamond or LMArena here"
        ),
        recommended_for=["vision", "long_context", "reasoning", "research"],
    ),
    "google/gemini-4-neon": ModelMetadata(
        model_class=ModelClass.PRO,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "A",
            TaskType.REASONING: "A",
            TaskType.VISION: "A",
            TaskType.LONG_CONTEXT: "A",
            TaskType.GENERAL: "A",
        },
        description="Google's Gemini 4 mid tier: fast, coding and agentic",
        notes="$3/$15 per 1M (OpenRouter, 2026-12-06)",
        recommended_for=["coding", "agentic", "general"],
    ),
    "google/gemini-4-hydrogen": ModelMetadata(
        model_class=ModelClass.FLASH,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "B",
            TaskType.REASONING: "B",
            TaskType.VISION: "A",
            TaskType.GENERAL: "B",
        },
        description="Google's Gemini 4 high-efficiency tier; takes text, image, video and audio",
        notes="$1.50/$7.50 per 1M (OpenRouter, 2026-12-06)",
        recommended_for=["quick_vision", "video", "fast_responses"],
    ),
    # === DeepSeek ===
    "~deepseek/deepseek-pro-latest": ModelMetadata(  # deepseek-v4-pro-0813
        model_class=ModelClass.PRO,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "A",
            TaskType.CODE_REVIEW: "A",
            TaskType.REASONING: "A",
            TaskType.LONG_CONTEXT: "A",
            TaskType.GENERAL: "A",
        },
        description="Open-weight DeepSeek flagship with a 1M context; text-only input",
        notes="DeepSeek V4 Pro leads open models on SWE-bench Verified (80.6%)",
        recommended_for=["coding", "code_review", "cost_effective"],
    ),
    "~deepseek/deepseek-flash-latest": ModelMetadata(  # deepseek-v4.1-flash-1017
        model_class=ModelClass.FLASH,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "B",
            TaskType.REASONING: "B",
            TaskType.GENERAL: "B",
        },
        description="DeepSeek's sparse MoE fast tier",
        recommended_for=["quick_tasks", "cost_effective"],
    ),
    # === Moonshot ===
    "~moonshotai/kimi-latest": ModelMetadata(  # kimi-k3
        model_class=ModelClass.PRO,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "A",
            TaskType.CODE_REVIEW: "A",
            TaskType.REASONING: "A",
            TaskType.CREATIVE: "S",
            TaskType.VISION: "A",
            TaskType.LONG_CONTEXT: "A",
            TaskType.GENERAL: "A",
        },
        description="Open-weight Moonshot flagship; takes text, image and video",
        notes="Kimi K3 ranks #2 on EQ-Bench creative writing",
        recommended_for=["creative", "frontend", "coding", "second_opinion"],
    ),
    # === Z.ai ===
    "~z-ai/glm-latest": ModelMetadata(  # glm-5.4
        model_class=ModelClass.PRO,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "A",
            TaskType.CODE_REVIEW: "A",
            TaskType.REASONING: "A",
            TaskType.LONG_CONTEXT: "A",
            TaskType.GENERAL: "A",
        },
        description="Open-weight Z.ai flagship for software engineering; 1M context",
        notes="Text-only input; runs on the Z.ai coding plan when ZAI_CODING_API_KEY is set",
        recommended_for=["coding", "long_context", "cost_effective"],
    ),
    "~z-ai/glm-flash-latest": ModelMetadata(  # glm-5.3-flash
        model_class=ModelClass.FLASH,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "B",
            TaskType.VISION: "B",
            TaskType.GENERAL: "B",
        },
        description="Z.ai's fast tier; takes text, image and video",
        notes="Runs on the Z.ai coding plan when ZAI_CODING_API_KEY is set",
        recommended_for=["quick_tasks", "quick_vision", "cost_effective"],
    ),
    # === Qwen (no alias on OpenRouter, pinned) ===
    "qwen/qwen4-max": ModelMetadata(
        model_class=ModelClass.PRO,
        context_window=1_000_000,
        strengths={
            TaskType.CODING: "A",
            TaskType.REASONING: "A",
            TaskType.VISION: "A",
            TaskType.LONG_CONTEXT: "A",
            TaskType.GENERAL: "A",
        },
        description="Alibaba's Qwen4 flagship; takes text, image and video",
        notes="$1.425/$4.275 per M tokens, 1M context",
        recommended_for=["vision", "multilingual", "general"],
    ),
    "qwen/qwen4-35b-a3b": ModelMetadata(
        model_class=ModelClass.FLASH,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "B",
            TaskType.VISION: "A",
            TaskType.GENERAL: "B",
        },
        description="Alibaba's open-weight Qwen4 multimodal tier; takes text, image and video",
        notes="$0.024/$0.144 per M tokens, 1M context",
        recommended_for=["quick_vision", "video", "cost_effective"],
    ),
    # === MiniMax (no alias on OpenRouter, pinned) ===
    "minimax/minimax-m4": ModelMetadata(
        model_class=ModelClass.PRO,
        context_window=1_000_000,
        strengths={
            TaskType.CODING: "A",
            TaskType.VISION: "B",
            TaskType.LONG_CONTEXT: "A",
            TaskType.GENERAL: "A",
        },
        description="Open-weight multimodal model for long agentic work; 1M context at $0.80/$3.10",
        notes=(
            "Rated from MiniMax's own M4-tier positioning "
            "and OpenRouter's listed modalities and context"
        ),
        recommended_for=["coding", "cost_effective"],
    ),
    # === Mistral (no alias on OpenRouter, pinned) ===
    "mistralai/mistral-large-4-0": ModelMetadata(
        model_class=ModelClass.PRO,
        context_window=1_048_576,
        strengths={
            TaskType.CODING: "A",
            TaskType.REASONING: "A",
            TaskType.VISION: "A",
            TaskType.LONG_CONTEXT: "A",
            TaskType.GENERAL: "A",
        },
        description="Frontier multimodal European model; 1M context at $0.70/$2.10",
        notes="Rated from Mistral's flagship tiering and published multimodal specs",
        recommended_for=["multilingual", "reasoning", "general"],
    ),
}


# Task-to-model recommendations, best first. The comment on each list names
# what its order rests on.
TASK_RECOMMENDATIONS: dict[TaskType, list[str]] = {
    # SWE-bench Verified, Terminal-Bench, Coding Agent Index (Sept 2026)
    TaskType.CODING: [
        "~openai/gpt-astra-latest",
        "~deepseek/deepseek-pro-latest",  # best open-weight, 80.6% SWE-bench Verified
        "~openai/gpt-sol-latest",
        "~moonshotai/kimi-latest",  # led LMArena's frontend-code board (July 2026)
        "~z-ai/glm-latest",
    ],
    # No ranked code-review benchmark exists: follows CODING, minus the
    # flagship-priced Astra, since reviews run often
    TaskType.CODE_REVIEW: [
        "~openai/gpt-sol-latest",
        "~deepseek/deepseek-pro-latest",
        "~moonshotai/kimi-latest",
        "~z-ai/glm-latest",
    ],
    # GPQA Diamond (Sept 2026)
    TaskType.REASONING: [
        "~openai/gpt-astra-latest",  # 96.1% (vendor-reported)
        "google/gemini-4-carbon",  # not yet scored; placed by tier
        "~deepseek/deepseek-pro-latest",
        "~openai/gpt-sol-latest",
    ],
    # EQ-Bench Longform creative writing (Sept 2026)
    TaskType.CREATIVE: [
        "~moonshotai/kimi-latest",  # #2 overall, top non-Anthropic
        "~openai/gpt-sol-latest",  # GPT-5.6 Sol was #3; GPT-6 not yet scored
        "google/gemini-4-carbon",
    ],
    # No vision leaderboard covers these models yet: ordered by tier, then by
    # the input modalities OpenRouter lists
    TaskType.VISION: [
        "google/gemini-4-carbon",  # text, image, video, audio
        "qwen/qwen4-max",  # text, image, video
        "~moonshotai/kimi-latest",  # text, image, video
        "google/gemini-4-hydrogen",  # text, image, video, audio
    ],
    # No long-context benchmark covers these models yet, and all four serve
    # about 1M tokens: ordered by rating
    TaskType.LONG_CONTEXT: [
        "google/gemini-4-carbon",  # rated S
        "~z-ai/glm-latest",
        "~deepseek/deepseek-pro-latest",
        "~openai/gpt-sol-latest",
    ],
    # LMArena text has not yet scored Gemini 4 Carbon, GPT-6 or the open-weight
    # models: Carbon placed first by tier (frontier pricing)
    TaskType.GENERAL: [
        "google/gemini-4-carbon",
        "~openai/gpt-sol-latest",
        "~moonshotai/kimi-latest",
        "~deepseek/deepseek-pro-latest",
        "~z-ai/glm-latest",
    ],
}


# Free tier recommendations. Free routes churn fastest of all; check them with
# scripts/check_models.py.
FREE_TIER_MODELS = [
    "google/gemma-4-31b-it:free",  # 262K, text/image/video
    "meta/muse-ember-1.1:free",  # 1M, text/image/video/file/audio
    "nvidia/nemotron-3.5-super-vl:free",  # 1M, text/image/video
    "nvidia/nemotron-3-ultra-550b-a55b:free",  # 1M, text
]


def get_model_metadata(model_id: str) -> ModelMetadata | None:
    """Get curated metadata for a model.

    Args:
        model_id: The model ID (e.g., '~z-ai/glm-latest').

    Returns:
        ModelMetadata if found, None otherwise.
    """
    # Try exact match first
    if model_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_id]

    # Try without version suffix (e.g., ':free', ':beta')
    base_id = model_id.split(":")[0]
    if base_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[base_id]

    # Try fuzzy match: an alias typed without its "~", or an ID that extends a
    # registry key. Not the reverse: an ID that is a prefix of a key (e.g.,
    # "mistral-large-4" vs "mistral-large-4-0") is not matched, so a shorter or
    # older model ID never inherits metadata from a newer pinned version key.
    model_lower = model_id.lower().lstrip("~")
    for reg_id, metadata in MODEL_REGISTRY.items():
        if reg_id.lower().lstrip("~") in model_lower:
            return metadata

    return None


def get_recommendations_for_task(task: TaskType, limit: int = 3) -> list[str]:
    """Get recommended models for a specific task type.

    Args:
        task: The type of task.
        limit: Maximum number of recommendations.

    Returns:
        List of recommended model IDs.
    """
    recommendations = TASK_RECOMMENDATIONS.get(task, TASK_RECOMMENDATIONS[TaskType.GENERAL])
    return recommendations[:limit]


def get_model_class_description(model_class: ModelClass) -> str:
    """Get a description of a model class.

    Args:
        model_class: The model class.

    Returns:
        Human-readable description.
    """
    descriptions = {
        ModelClass.FLASH: "Fast & cost-effective - good for simple tasks, quick responses",
        ModelClass.PRO: "Balanced quality/cost - recommended for most tasks",
        ModelClass.DEEP: "Maximum quality - complex reasoning, long context, quality-critical",
    }
    return descriptions.get(model_class, "Unknown class")


def generate_model_guide() -> str:
    """Generate a human-readable model selection guide.

    Returns:
        Markdown-formatted guide string.
    """
    lines = [
        "# Model Selection Guide",
        "",
        "## Quick Reference by Task",
        "",
    ]

    for task in TaskType:
        task_name = task.value.replace("_", " ").title()
        recommendations = get_recommendations_for_task(task, limit=3)
        models_str = ", ".join(recommendations)
        lines.append(f"**{task_name}**: {models_str}")

    lines.extend(
        [
            "",
            "## Model Classes",
            "",
            f"- **Flash**: {get_model_class_description(ModelClass.FLASH)}",
            f"- **Pro**: {get_model_class_description(ModelClass.PRO)}",
            f"- **Deep**: {get_model_class_description(ModelClass.DEEP)}",
            "",
            "## Free Tier Options",
            "",
        ]
    )

    for model in FREE_TIER_MODELS:
        lines.append(f"- {model}")

    return "\n".join(lines)
