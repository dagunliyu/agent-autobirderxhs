"""Agent core - agent loop and orchestration.

Strategy:
- Default: CodeAgent (model generates Python code to call tools - most stable with Gemma 4)
- Fallback: ToolCallingAgent (native function calling, may have JSON parsing issues with Gemma 4)
- Use /mode command in REPL to toggle.
"""

from smolagents import ToolCallingAgent, CodeAgent

from config import Config
from llm import create_smolagents_model
from tools import ALL_TOOLS
from utils.logger import logger


class OllamaAgent:
    """Task automation agent backed by Ollama + Gemma 4."""

    def __init__(self, config: Config | None = None, use_code_agent: bool = True):
        self.config = config or Config.from_env()
        self.model = create_smolagents_model(self.config.llm)
        self.agent = self._build_agent(use_code_agent)
        logger.info(
            "Agent initialized: model=%s, tools=%d, mode=%s",
            self.config.llm.model_name,
            len(ALL_TOOLS),
            "CodeAgent" if use_code_agent else "ToolCallingAgent",
        )

    def _build_agent(self, use_code_agent: bool):
        """Build the smolagents agent instance."""
        if use_code_agent:
            return CodeAgent(
                tools=ALL_TOOLS,
                model=self.model,
                max_steps=self.config.agent.max_tool_rounds,
            )
        return ToolCallingAgent(
            tools=ALL_TOOLS,
            model=self.model,
            max_steps=self.config.agent.max_tool_rounds,
        )

    def run(self, prompt: str) -> str:
        """Run the agent with a single prompt and return the response."""
        try:
            return self.agent.run(prompt)
        except Exception as e:
            logger.error("Agent run failed: %s", e)
            raise

    def chat(self, message: str, history: list[dict] | None = None) -> str:
        """Run the agent with optional conversation history.

        Args:
            message: The user message
            history: List of {"role": "user"|"assistant", "content": "..."} dicts
        """
        if history:
            # Prepend system prompt and history as context in the message
            context_parts = []
            for msg in history[-self.config.agent.history_limit:]:
                role = "User" if msg["role"] == "user" else "Assistant"
                context_parts.append(f"{role}: {msg['content']}")
            full_prompt = "\n".join(context_parts) + f"\nUser: {message}"
        else:
            full_prompt = message

        return self.run(full_prompt)
