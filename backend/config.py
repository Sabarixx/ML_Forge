"""Application configuration loaded once from environment variables.

Keeping configuration centralized prevents scattered ``os.getenv`` calls,
eliminates hardcoded production secrets, and resolves storage paths relative to
the backend directory regardless of the working directory Uvicorn uses.
"""

import logging
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger("mlforge.config")

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"

# Load backend/.env if present; real process environment variables always win.
load_dotenv(BASE_DIR / ".env")

_INSECURE_PLACEHOLDERS = {"", "fallback-insecure-secret", "changeme", "secret"}


def _normalize_database_url(raw_url: str | None) -> str:
    """Return a SQLAlchemy-compatible database URL defaulting to local SQLite."""
    if not raw_url:
        return f"sqlite:///{STORAGE_DIR / 'mlforge.db'}"
    # Render and Heroku sometimes expose postgres:// instead of postgresql://.
    if raw_url.startswith("postgres://"):
        return raw_url.replace("postgres://", "postgresql://", 1)
    return raw_url


def _resolve_secret_key(environment: str) -> str:
    """Load JWT signing key, failing fast in production if missing or weak."""
    raw = os.getenv("SECRET_KEY", "").strip()
    if raw in _INSECURE_PLACEHOLDERS or len(raw) < 16:
        if environment == "production":
            raise RuntimeError(
                "SECRET_KEY environment variable must be set to at least 16 "
                "characters when ENVIRONMENT=production."
            )
        logger.warning(
            "SECRET_KEY not set or too short; using an ephemeral random key for %s.",
            environment,
        )
        return secrets.token_urlsafe(32)
    return raw


def _parse_allowed_origins() -> list[str]:
    """Parse explicit CORS origins instead of combining '*' with credentials."""
    default_origins = [
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "https://agent-6a3821c0f88d11--symphonious-phoenix-b11977.netlify.app",
    ]
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return default_origins
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


class Settings:
    """Strongly-typed runtime settings for the MLForge backend."""

    def __init__(self) -> None:
        self.ENVIRONMENT: str = os.getenv(
            "ENVIRONMENT", os.getenv("ENV", "development")
        ).strip().lower()

        self.SECRET_KEY: str = _resolve_secret_key(self.ENVIRONMENT)
        self.ALGORITHM: str = os.getenv("ALGORITHM", "HS256")
        self.ACCESS_TOKEN_EXPIRE_MINUTES: int = int(
            os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440")
        )

        self.DATABASE_URL: str = _normalize_database_url(os.getenv("DATABASE_URL"))
        self.STORAGE_DIR: Path = STORAGE_DIR
        self.UPLOAD_DIR: Path = Path(
            os.getenv("UPLOAD_DIR", str(STORAGE_DIR / "datasets"))
        )
        self.MODELS_DIR: Path = Path(
            os.getenv("MODELS_DIR", str(STORAGE_DIR / "models"))
        )

        self.ALLOWED_ORIGINS: list[str] = _parse_allowed_origins()
        self.ALLOWED_ORIGIN_REGEX: str | None = os.getenv(
            "ALLOWED_ORIGIN_REGEX",
            r"^https://(([a-z0-9-]+--)?symphonious-phoenix-b11977\.netlify\.app|sabarixx\.github\.io|[a-z0-9-]*ml-?forge[a-z0-9-]*\.(vercel\.app|netlify\.app)|[a-z0-9-]+-saba47559-4373s-projects\.vercel\.app)$",
        )

        self.MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "10"))
        self.MAX_UPLOAD_BYTES: int = self.MAX_UPLOAD_MB * 1024 * 1024
        self.RATE_LIMIT_ENABLED: bool = (
            os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower() == "true"
        )


settings = Settings()
