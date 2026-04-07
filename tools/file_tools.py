"""File operation tools: read, write, list."""

import os
from smolagents import tool


@tool
def read_file(filepath: str) -> str:
    """Read the contents of a file.

    Args:
        filepath: Absolute or relative path to the file
    """
    try:
        filepath = os.path.expanduser(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        if len(content) > 8000:
            return content[:8000] + f"\n... [truncated, total {len(content)} chars]"
        return content
    except FileNotFoundError:
        return f"Error: File not found: {filepath}"
    except PermissionError:
        return f"Error: Permission denied: {filepath}"
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def write_file(filepath: str, content: str) -> str:
    """Write content to a file. Creates parent directories if needed.

    Args:
        filepath: Absolute or relative path to the file
        content: The text content to write
    """
    try:
        filepath = os.path.expanduser(filepath)
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to {filepath}"
    except PermissionError:
        return f"Error: Permission denied: {filepath}"
    except Exception as e:
        return f"Error writing file: {e}"


@tool
def list_directory(dirpath: str) -> str:
    """List files and directories at the given path.

    Args:
        dirpath: Absolute or relative path to the directory
    """
    try:
        dirpath = os.path.expanduser(dirpath)
        if not os.path.isdir(dirpath):
            return f"Error: Not a directory: {dirpath}"
        entries = os.listdir(dirpath)
        if not entries:
            return f"Directory is empty: {dirpath}"
        lines = []
        for entry in sorted(entries):
            full = os.path.join(dirpath, entry)
            if os.path.isdir(full):
                lines.append(f"  {entry}/")
            else:
                size = os.path.getsize(full)
                lines.append(f"  {entry}  ({size} bytes)")
        return f"Contents of {dirpath}:\n" + "\n".join(lines)
    except PermissionError:
        return f"Error: Permission denied: {dirpath}"
    except Exception as e:
        return f"Error listing directory: {e}"


ALL_TOOLS = [read_file, write_file, list_directory]
