"""Logging utilities."""

import logging
import sys


def setup_logger(name: str = "ollama_agent", level: int = logging.INFO) -> logging.Logger:
    """Create and configure a logger with console output."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("[%(levelname)s] %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = setup_logger()
