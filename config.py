"""Configuration constants for the OpenAI-compatible MoA server."""

import os
from typing import List


def _split_list(value: str) -> List[str]:
    """Split a comma-separated list from an environment variable."""
    return [item.strip() for item in value.split(",") if item.strip()]


_env_ref = os.environ.get("MOA_REFERENCE_MODELS")
_env_agg = os.environ.get("MOA_AGGREGATOR_MODEL")

# These are downstream OpenAI-compatible API model names, not local model IDs.
# Set them to whatever your downstream server exposes, for example names served
# by vLLM, LiteLLM, Ollama's OpenAI endpoint, Together, OpenRouter, or OpenAI.
DEFAULT_REFERENCE_MODELS: List[str] = (
    _split_list(_env_ref)
    if _env_ref
    else [
        "Qwen3.4-4B",
        "Gemma4-E4B",
    ]
)

DEFAULT_AGGREGATOR_MODEL: str = _env_agg if _env_agg else "Gemma4-E4B"

DEFAULT_TEMPERATURE: float = float(os.environ.get("MOA_TEMPERATURE", "0.7"))
DEFAULT_MAX_TOKENS: int = int(os.environ.get("MOA_MAX_TOKENS", "512"))

__all__ = [
    "DEFAULT_REFERENCE_MODELS",
    "DEFAULT_AGGREGATOR_MODEL",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_MAX_TOKENS",
]
