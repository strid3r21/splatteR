"""Configuration settings for splatteR."""

from __future__ import annotations

import os
from pathlib import Path


class Settings:
    """Application settings loaded from environment variables."""

    APP_NAME: str = "splatteR"
    HOST: str = os.getenv("SPLATTER_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("SPLATTER_PORT", "8080"))

    # Storage directories (mounted as volumes in Docker / Unraid)
    DATA_DIR: Path = Path(os.getenv("SPLATTER_DATA_DIR", "/data")).resolve()
    CACHE_DIR: Path = Path(os.getenv("SPLATTER_CACHE_DIR", "/cache")).resolve()

    # Optional read-only media folder (e.g. an Unraid share) to pick photos/videos from
    MEDIA_DIR: Path = Path(os.getenv("SPLATTER_MEDIA_DIR", "/media")).resolve()

    # Optional static frontend build directory
    FRONTEND_DIST_DIR: Path = Path(
        os.getenv(
            "SPLATTER_FRONTEND_DIST",
            str(Path(__file__).resolve().parents[2] / "frontend" / "dist"),
        )
    ).resolve()

    # Model configuration
    DEFAULT_BACKEND: str = os.getenv("SPLATTER_DEFAULT_BACKEND", "sharp")
    SHARP_CHECKPOINT: str | None = os.getenv("SHARP_CHECKPOINT") or None
    MAX_UPLOAD_MB: int = int(os.getenv("SPLATTER_MAX_UPLOAD_MB", "50"))
    # Public address of this server (e.g. https://splatter.example.com), for links the MCP
    # server hands to agents. Empty: taken from each request's Host / X-Forwarded-* headers.
    PUBLIC_URL: str = os.getenv("SPLATTER_PUBLIC_URL", "").strip()
    MAX_PLY_MB: int = int(os.getenv("SPLATTER_MAX_PLY_MB", "1024"))
    MAX_VIDEO_MB: int = int(os.getenv("SPLATTER_MAX_VIDEO_MB", "500"))

    # Authentication & admin bootstrap (configured in Unraid template / env)
    ADMIN_USER: str = os.getenv("SPLATTER_ADMIN_USER", "admin").strip() or "admin"
    ADMIN_PASSWORD: str = os.getenv("SPLATTER_ADMIN_PASSWORD", "splatter")
    ADMIN_PASSWORD_EXPLICIT: bool = bool(os.getenv("SPLATTER_ADMIN_PASSWORD"))
    SESSION_SECRET: str | None = os.getenv("SPLATTER_SESSION_SECRET") or None

    # OpenAI-compatible Vision-LLM Director (e.g. llama-swap / Ollama)
    VLM_API_URL: str = os.getenv("SPLATTER_VLM_API_URL", "").strip()
    VLM_MODEL: str = os.getenv("SPLATTER_VLM_MODEL", "").strip()
    VLM_API_KEY: str = os.getenv("SPLATTER_VLM_API_KEY", "not-needed").strip()

    def ensure_dirs(self) -> None:
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        (self.DATA_DIR / "scenes").mkdir(parents=True, exist_ok=True)
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
