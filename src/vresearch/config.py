"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the vresearch pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys & Endpoints
    gemini_api_key: str = ""
    groq_api_key: str = ""
    openrouter_api_key: str = ""
    deepseek_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"

    # Model Routing
    pass1_model: str = "gemini:gemini-3.5-flash-lite"
    synthesis_model: str = "gemini:gemini-3.5-flash-lite"
    fallback_model: str = ""

    # Storage & Obsidian Vault
    data_dir: Path = Path("./data")
    obsidian_vault_path: Path = Path("./vault")
    pdf_output_dir: Path = Path("./output/pdfs")
    include_vault_transcripts: bool = True
    entity_hub_min_videos: int = Field(default=2, ge=1)

    # Ingestion, Segmentation & Rate Limiting
    subtitle_sleep_seconds: float = Field(default=2.5, ge=0.0)
    max_concurrent_analyses: int = Field(default=2, ge=1, le=8)
    gemini_rpm_limit: int = Field(default=10, ge=1)
    single_pass_token_limit: int = Field(default=25_000, ge=2000)
    chunk_target_tokens: int = Field(default=12_000, ge=1000)
    chunk_overlap_seconds: int = Field(default=300, ge=30)
    synthesis_single_pass_token_limit: int = Field(default=250_000, ge=10_000)

    # Audio Transcription Fallback
    groq_whisper_daily_seconds_limit: int = Field(default=28_800, ge=0)
    local_whisper_model: str = "large-v3-turbo"
    local_whisper_compute_type: str = "int8"
    local_whisper_device: str = "auto"
    ytdlp_cookies_from_browser: str = ""

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "state.db"

    def ensure_directories(self) -> None:
        """Create required local storage and output directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.obsidian_vault_path.mkdir(parents=True, exist_ok=True)
        self.pdf_output_dir.mkdir(parents=True, exist_ok=True)


def parse_model_spec(spec: str) -> tuple[str, str]:
    """Parse '<provider>:<model_id>' into (provider, model_id)."""
    if ":" not in spec:
        return "gemini", spec.strip()
    provider, model_id = spec.split(":", 1)
    return provider.strip().lower(), model_id.strip()
