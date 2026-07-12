"""OpenAI-compatible Mixture-of-Agents server package.

All downstream model calls are routed through OpenAI-compatible Chat
Completions APIs.  The package does not load local ``transformers`` models.
"""

from .config import DEFAULT_AGGREGATOR_MODEL, DEFAULT_REFERENCE_MODELS  # noqa: F401
from .moa import MixtureOfAgents  # noqa: F401
