"""
Central configuration for the app.
All values come from environment variables so no secrets are ever hardcoded.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # reads a local .env file if present


class Settings:
    # LLM provider settings
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "claude-haiku-5-5")
    # USD per million tokens, for the dashboard's cost estimate (Haiku 5.5 list price).
    # Update these if you change LLM_MODEL.
    PRICE_INPUT_PER_MTOK: float = float(os.getenv("PRICE_INPUT_PER_MTOK", "0.10"))
    PRICE_OUTPUT_PER_MTOK: float = float(os.getenv("PRICE_OUTPUT_PER_MTOK", "0.50"))

    # Everything the app writes (SQLite db, vectors, uploads) lives under DATA_DIR
    DATA_DIR: str = os.getenv("DATA_DIR", "./data")

    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR}/app.db")

    # Vector store (Chroma persists to disk here)
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", f"{DATA_DIR}/chroma")
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", f"{DATA_DIR}/uploads")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "documents")

    # Chunking: "paragraph" or "fixed" (see eval/ for how they compare)
    CHUNK_STRATEGY: str = os.getenv("CHUNK_STRATEGY", "paragraph")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "400"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # Retrieval
    TOP_K: int = int(os.getenv("TOP_K", "4"))

    # Security
    MAX_QUERY_LENGTH: int = int(os.getenv("MAX_QUERY_LENGTH", "1000"))
    MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "10"))


settings = Settings()
