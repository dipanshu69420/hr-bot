"""
Central Configuration — HR Recruitment Bot
All settings are loaded from environment variables with sensible defaults.
Copy .env.example → .env and fill in your values.
"""

from __future__ import annotations
import os
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All configuration for the HR Bot.
    Values are read from environment variables (case-insensitive).
    Falls back to defaults where safe.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────
    APP_NAME: str = "HR Recruitment Assistant"
    APP_ENV: Literal["development", "staging", "production"] = "development"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    API_PORT: int = 8080

    # ── LLM Provider ────────────────────────────
    # Options: "gemini" | "ollama" | "openai"
    LLM_PROVIDER: Literal["gemini", "ollama", "openai"] = "gemini"

    # ── Gemini (Google AI Studio — FREE tier available) ──
    # Get free API key: https://aistudio.google.com/app/apikey
    # Free limits: 1,500 requests/day, 1M tokens/min on Flash
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.0-flash"          # fastest, free
    # GEMINI_MODEL: str = "gemini-2.0-flash-lite"   # even cheaper
    # GEMINI_MODEL: str = "gemini-1.5-pro"          # more capable, lower free quota

    # ── Ollama (Fully local — zero cost, no internet needed) ──
    # Install: https://ollama.ai  |  then: ollama pull llama3.1
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.1"          # good balance of speed + quality
    # OLLAMA_MODEL: str = "mistral"         # fast, good for classification
    # OLLAMA_MODEL: str = "gemma2:9b"       # Google's open model, strong reasoning
    # OLLAMA_MODEL: str = "qwen2.5:7b"      # strong on structured output

    # ── OpenAI (paid, but cheap with gpt-4o-mini) ──
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"

    # ── Embeddings ───────────────────────────────
    # Options: "google" | "ollama" | "huggingface"
    EMBEDDING_PROVIDER: Literal["google", "ollama", "huggingface"] = "google"

    # Google embeddings (free with API key, 768-dim)
    GOOGLE_EMBEDDING_MODEL: str = "models/text-embedding-004"

    # Ollama embeddings (local, no API key)
    OLLAMA_EMBEDDING_MODEL: str = "nomic-embed-text"   # 768-dim, fast

    # HuggingFace embeddings (local, no API key needed)
    HF_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"  # 384-dim, lightweight

    # ── Vector Store ─────────────────────────────
    # Options: "chroma" (local/free) | "opensearch" (AWS) | "pinecone"
    VECTOR_STORE: Literal["chroma", "opensearch", "pinecone", "faiss"] = "chroma"

    # ChromaDB (local, zero config, great for dev)
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    CHROMA_COLLECTION: str = "hr-documents"

    # OpenSearch (AWS production)
    OPENSEARCH_URL: str = "https://your-opensearch-endpoint.us-east-1.aoss.amazonaws.com"
    OPENSEARCH_INDEX: str = "hr-documents"
    OPENSEARCH_AWS_REGION: str = "us-east-1"

    # Pinecone
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX: str = "hr-documents"
    PINECONE_ENVIRONMENT: str = "us-east-1-aws"

    # ── Memory / Checkpointing ────────────────────
    # Options: "redis" (production) | "sqlite" (local dev, zero config)
    CHECKPOINTER: Literal["redis", "sqlite", "memory"] = "sqlite"

    REDIS_URL: str = "redis://:mypassword@127.0.0.1:6380"
    SQLITE_DB_PATH: str = "./hr_bot_checkpoints.db"

    # ── Long-Term Memory ─────────────────────────
    # Options: "dynamodb" (AWS) | "sqlite" (local)
    MEMORY_BACKEND: Literal["dynamodb", "sqlite"] = "sqlite"

    DYNAMODB_TABLE: str = "hr-bot-memory"
    DYNAMODB_REGION: str = "us-east-1"
    MEMORY_SQLITE_PATH: str = "./hr_bot_memory.db"
    MEMORY_TTL_DAYS: int = 90

    # ── Document Storage ─────────────────────────
    # Options: "s3" (AWS) | "local" (dev)
    DOC_STORAGE: Literal["s3", "local"] = "local"

    S3_BUCKET: str = "hr-recruitment-docs"
    LOCAL_DOCS_PATH: str = "./docs"

    # ── RAG Settings ─────────────────────────────
    RAG_TOP_K: int = 5                      # docs to retrieve
    RAG_SCORE_THRESHOLD: float = 0.35       # minimum similarity score
    RAG_RERANK: bool = True                 # use cross-encoder reranking
    RAG_CHUNK_SIZE: int = 512               # tokens per chunk (semantic chunker target)
    RAG_CHUNK_OVERLAP: int = 64             # overlap between chunks
    DENSE_WEIGHT: float = 0.7               # weight for semantic (dense) search
    SPARSE_WEIGHT: float = 0.3             # weight for keyword (BM25) search

    # ── Reranker ─────────────────────────────────
    # Options: "cross_encoder" | "cohere" | "none"
    RERANKER: Literal["cross_encoder", "cohere", "none"] = "cross_encoder"
    CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    COHERE_API_KEY: str = ""

    # ── ATS Integration ───────────────────────────
    # Options: "greenhouse" | "workday" | "mock"
    ATS_PROVIDER: Literal["greenhouse", "workday", "mock"] = "mock"
    GREENHOUSE_API_KEY: str = ""
    GREENHOUSE_BASE_URL: str = "https://harvest.greenhouse.io/v1"
    WORKDAY_TENANT: str = ""
    WORKDAY_CLIENT_ID: str = ""
    WORKDAY_CLIENT_SECRET: str = ""

    # ── Calendar Integration ──────────────────────
    CALENDAR_PROVIDER: Literal["google", "calendly", "mock"] = "mock"
    GOOGLE_CALENDAR_CREDENTIALS: str = ""   # path to credentials.json
    CALENDLY_API_KEY: str = ""

    # ── Salary Data ───────────────────────────────
    SALARY_PROVIDER: Literal["levels_fyi", "mock"] = "mock"
    LEVELS_FYI_API_KEY: str = ""

    # ── Auth ──────────────────────────────────────
    AUTH_PROVIDER: Literal["cognito", "jwt", "none"] = "none"
    JWT_SECRET_KEY: str = "change-me-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60 * 24        # 24 hours
    COGNITO_USER_POOL_ID: str = ""
    COGNITO_CLIENT_ID: str = ""
    COGNITO_REGION: str = "us-east-1"

    # ── Rate Limiting ─────────────────────────────
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_PER_MINUTE: int = 30          # requests per user per minute
    RATE_LIMIT_PER_DAY: int = 500

    # ── Context Management ────────────────────────
    MAX_CONTEXT_TOKENS: int = 6000           # token budget before compression
    SUMMARY_TRIGGER_TOKENS: int = 5000       # start summarizing at this threshold
    MAX_HISTORY_MESSAGES: int = 20           # max messages before forced compression
    KEEP_RECENT_MESSAGES: int = 4            # messages to keep when compressing

    # ── Observability ─────────────────────────────
    LANGSMITH_ENABLED: bool = False
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_PROJECT: str = "hr-recruitment-bot"
    LANGCHAIN_TRACING_V2: bool = False


# ── Singleton ────────────────────────────────────
settings = Settings()

# ── Auto-configure LangSmith if enabled ──────────
if settings.LANGSMITH_ENABLED and settings.LANGSMITH_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGSMITH_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGSMITH_PROJECT