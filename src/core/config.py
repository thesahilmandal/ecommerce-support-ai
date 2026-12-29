from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, type-validated application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = (
        "postgresql://support_user:support_password@db:5432/ecommerce_support"
    )

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    fast_model: str = "qwen2.5:3b"
    complex_model: str = "qwen2.5:3b"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so .env is parsed once."""
    return Settings()
