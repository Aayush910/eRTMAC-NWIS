"""Central application settings.

Values come from environment variables or the .env file. Every other module
imports `settings` from here instead of hardcoding values.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "eRTMAC-NWIS"
    app_version: str = "0.1.0"
    debug: bool = True

    # Database (SQLite now; change this one line to move to PostgreSQL later)
    database_url: str = "sqlite:///./data/nwis.db"

    # Local LLM through Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"

    # Comma-separated list of frontend addresses allowed to call this API
    cors_origins: str = "http://localhost:5173"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()