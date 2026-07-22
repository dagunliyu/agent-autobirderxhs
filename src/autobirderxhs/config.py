import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Project Configuration Management using Pydantic Settings.
    Loads configurations from environment variables or .env file.
    """
    # LLM & Embeddings Credentials
    openai_api_key: Optional[str] = None
    openai_api_base: Optional[str] = "https://api.openai.com/v1"
    
    # Model configuration
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536
    
    # Local GGUF Model Path (Set to enable Local LLM mode)
    local_gguf_path: Optional[str] = None
    
    # RAG Directory configurations
    knowledge_dir: Path = Path("data/knowledge")
    vectorstore_dir: Path = Path("data/vectorstore")
    
    # Log Configuration
    log_level: str = "INFO"
    
    # Pydantic Configuration
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def __init__(self, **values):
        super().__init__(**values)
        # Ensure directories exist
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
