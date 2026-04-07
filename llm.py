"""LLM client wrapper for Ollama via OpenAI-compatible API.

Provides two backends:
1. Smolagents LiteLLMModel (primary) - for ToolCallingAgent / CodeAgent
2. OpenAI client (fallback) - for direct API calls if smolagents has issues
"""

from openai import OpenAI
from smolagents import LiteLLMModel

from config import LLMConfig


def create_smolagents_model(config: LLMConfig) -> LiteLLMModel:
    """Create a smolagents-compatible model instance for Ollama.

    Uses litellm's 'openai/' prefix to route through OpenAI-compatible API,
    pointing api_base at Ollama's /v1 endpoint.
    """
    return LiteLLMModel(
        model_id=f"openai/{config.model_name}",
        api_base=config.api_base,
        api_key=config.api_key,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )


def create_openai_client(config: LLMConfig) -> OpenAI:
    """Create an OpenAI client pointed at Ollama.

    Fallback for direct API calls without smolagents.
    """
    return OpenAI(
        base_url=config.api_base,
        api_key=config.api_key,
        timeout=config.timeout,
    )
