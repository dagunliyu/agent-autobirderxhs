"""Ollama Gemma 4 Agent - REPL entry point.

Run from ollama-agent directory:
    python main.py
"""

import sys
import os

# Ensure the current directory is on the path for direct imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from config import Config
from agent import OllamaAgent
from utils.logger import logger


def print_banner(console: Console):
    console.print(Panel(
        "[bold cyan]Ollama Gemma 4 Agent[/bold cyan]\n"
        "Task automation with tool calling\n\n"
        "[dim]Commands: /quit  /clear  /mode  /help[/dim]",
        border_style="cyan",
    ))


def main():
    console = Console()
    print_banner(console)

    config = Config.from_env()
    console.print(f"  Model: [green]{config.llm.model_name}[/green]")
    console.print(f"  API:   [dim]{config.llm.api_base}[/dim]")
    console.print(f"  Agent: [dim]ToolCallingAgent[/dim]\n")

    use_code_agent = True
    agent = OllamaAgent(config, use_code_agent=use_code_agent)
    history: list[dict] = []

    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.startswith("/"):
            cmd = user_input.lower().split()[0]
            if cmd == "/quit":
                console.print("[dim]Goodbye![/dim]")
                break
            elif cmd == "/clear":
                history.clear()
                console.print("[dim]History cleared.[/dim]")
                continue
            elif cmd == "/mode":
                use_code_agent = not use_code_agent
                mode_name = "CodeAgent" if use_code_agent else "ToolCallingAgent"
                console.print(f"[yellow]Switched to {mode_name}[/yellow]")
                agent = OllamaAgent(config, use_code_agent=use_code_agent)
                continue
            elif cmd == "/help":
                console.print(
                    "[bold]/quit[/bold]  - Exit\n"
                    "[bold]/clear[/bold] - Clear conversation history\n"
                    "[bold]/mode[/bold]  - Toggle ToolCallingAgent / CodeAgent\n"
                    "[bold]/help[/bold]  - Show this help"
                )
                continue
            else:
                console.print(f"[red]Unknown command: {user_input}[/red]")
                continue

        # Run agent
        try:
            console.print("[dim]Thinking...[/dim]")
            response = agent.chat(user_input, history)
            console.print(f"\n[bold green]Agent[/bold green]: {response}")

            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": response})
        except Exception as e:
            logger.error("Error: %s", e)
            console.print(f"\n[red]Error: {e}[/red]")
            console.print("[dim]Try /mode to switch to CodeAgent if tool calling fails.[/dim]")


if __name__ == "__main__":
    main()
