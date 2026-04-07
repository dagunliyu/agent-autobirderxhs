"""Built-in tools: calculator, time, web search, etc."""

import math
from datetime import datetime
from smolagents import tool


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely.

    Args:
        expression: The math expression to evaluate, e.g. "2 + 3 * 4" or "sqrt(16)"
    """
    try:
        # Allow only safe math operations
        allowed = {
            "abs": abs, "round": round, "min": min, "max": max,
            "sum": sum, "pow": pow,
            "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
            "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "pi": math.pi, "e": math.e,
        }
        result = eval(expression, {"__builtins__": {}}, allowed)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


@tool
def get_current_time() -> str:
    """Get the current date and time."""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S %A")


@tool
def web_search(query: str) -> str:
    """Search the web for information. Returns a placeholder result.

    Args:
        query: The search query string
    """
    return (
        f"[Web Search] Searched for: '{query}'\n"
        f"Note: Web search is a placeholder. "
        f"Replace this tool with a real search API (e.g., DuckDuckGo, Tavily) for production use."
    )


# Export all tools for easy registration
ALL_TOOLS = [calculator, get_current_time, web_search]
