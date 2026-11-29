"""Central application settings.

Values come from environment variables or the .env file. Every other module
imports `settings` from here instead of hardcoding values.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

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
    ocr_max_pages: int = 50
    ocr_low_confidence: float = 70.0

    # Embeddings. Documents and questions must use the SAME model.
    # If you switch to all-MiniLM-L6-v2, also set EMBEDDING_QUERY_PREFIX= (empty) and rebuild the index.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_device: str = "auto"      # auto = GPU if available, else CPU
    embedding_batch_size: int = 32

    # Vector database (ChromaDB, stored on disk, relative to the backend folder)
    chroma_dir: str = "chroma_db"
    chroma_collection: str = "nwis_chunks"
    auto_index_on_upload: bool = True

    # Retrieval (rag_min_score is a starting guess; we tune it with real measurements)
    rag_top_k: int = 6
    rag_min_score: float = 0.30
    rag_max_context_chars: int = 6000
    rag_retrieval_mode: str = "hybrid"  # vector, bm25 or hybrid
        # Reranking (optional second-stage model that re-reads the best candidates)
    rerank_enabled: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 20
    rerank_min_score: Optional[float] = None   # evidence gate; set only after measuring (see evaluate)

    # Load the embedding model in the background when the server starts
    warmup_on_startup: bool = True

    auth_required: bool = False        # False: no login needed (fine for evaluation). True: every protected route needs a token
    secret_key: str = "dev-only-secret-change-me-before-real-use-0123456789"
    access_token_minutes: int = 480
    # Nearby wells
    nearby_default_radius_km: float = 10.0
    nearby_max_radius_km: float = 500.0

    # Local LLM through Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096
    llm_timeout_seconds: int = 180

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