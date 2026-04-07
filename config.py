"""Configuration management for Ollama Agent."""

import os
from dataclasses import dataclass, field


@dataclass
class LLMConfig:
    """LLM connection configuration."""

    api_base: str = "http://localhost:11434/v1"
    model_name: str = "gemma4:e2b"  # MoE, better tool calling than 8B Dense
    api_key: str = "ollama"  # Ollama doesn't require a real key
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout: int = 120

    # Disable reasoning mode to avoid tool calling format conflicts
    reasoning: bool = False
    # Disable streaming to avoid known Gemma 4 streaming tool_calls bug
    stream: bool = False


@dataclass
class AgentConfig:
    """Agent behavior configuration."""

    max_tool_rounds: int = 10  # Max tool calling iterations per query
    verbose: bool = True  # Print thinking/tool calls to console
    history_limit: int = 50  # Max messages to keep in context


@dataclass
class Config:
    """Top-level configuration, merges all sub-configs."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables with defaults."""
        return cls(
            llm=LLMConfig(
                api_base=os.getenv("OLLAMA_API_BASE", "http://localhost:11434/v1"),
                model_name=os.getenv("OLLAMA_MODEL", "gemma4:e2b"),
                api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
                temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.7")),
                max_tokens=int(os.getenv("OLLAMA_MAX_TOKENS", "4096")),
                timeout=int(os.getenv("OLLAMA_TIMEOUT", "120")),
            ),
            agent=AgentConfig(
                max_tool_rounds=int(os.getenv("AGENT_MAX_TOOL_ROUNDS", "10")),
                verbose=os.getenv("AGENT_VERBOSE", "true").lower() == "true",
                history_limit=int(os.getenv("AGENT_HISTORY_LIMIT", "50")),
            ),
        )
