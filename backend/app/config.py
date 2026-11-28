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

    # Uploaded documents (relative to the backend folder, like the database)
    raw_dir: str = "data/raw"
    upload_max_mb: int = 25

    # OCR (Tesseract). Override TESSERACT_CMD in .env if you installed it elsewhere.
    ocr_enabled: bool = True
    tesseract_cmd: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    ocr_language: str = "eng"
    ocr_dpi: int = 300
    ocr_max_pages: int = 50            # safety limit per document
    ocr_low_confidence: float = 70.0   # pages below this are flagged in the metadata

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

    @property
    def upload_max_bytes(self) -> int:
        return self.upload_max_mb * 1024 * 1024


settings = Settings()