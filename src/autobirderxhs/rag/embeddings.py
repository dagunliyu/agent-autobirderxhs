import os
from typing import Any
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from loguru import logger

from autobirderxhs.config import settings


class EmbeddingManager:
    """
    Manager for loading, caching, and configuring embedding models.
    Supports OpenAI Embeddings as the default, and is extensible for HuggingFace/Ollama/etc.
    """
    @staticmethod
    def get_embeddings() -> Embeddings:
        """
        Returns a configured LangChain Embeddings instance based on settings.
        """
        # Checks if OpenAI Embeddings should be used
        if settings.openai_api_key:
            logger.info(f"Initializing OpenAIEmbeddings with model: {settings.embedding_model}")
            return OpenAIEmbeddings(
                api_key=settings.openai_api_key,
                base_url=settings.openai_api_base,
                model=settings.embedding_model
            )
        else:
            # Fallback mock or local embedding provider if API key is not present.
            # In a production environment, you might fallback to local HuggingFace or Ollama.
            logger.warning("No OpenAI API key specified. Using FakeEmbeddings for testing/sandbox purposes.")
            from langchain_core.embeddings import FakeEmbeddings
            return FakeEmbeddings(size=settings.embedding_dimension)
