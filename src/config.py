from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = "ipynb-to-mlops-agent"
    app_version: str = "0.1.0"

    llm_provider: str = "openai"
    llm_api_key: SecretStr | None = None
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_max_tokens: int = 8192
    llm_timeout_seconds: float = 120.0
    ollama_fallback_enabled: bool = True
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout_seconds: float = 180.0

    workspaces_dir: Path = Path("workspaces")
    jobs_db_path: Path = Path("workspaces/jobs.db")
    database_url: str | None = None
    redis_url: str | None = None
    redis_queue_name: str = "mlops:jobs"

    storage_backend: str = "local"  # "local" | "azure" | "s3"
    azure_storage_connection_string: SecretStr | None = None
    azure_storage_container: str = "mlops-artifacts"
    s3_bucket: str | None = None
    s3_region: str = "us-east-1"
    s3_endpoint_url: str | None = None

    max_repair_retries: int = 3
    max_debug_retries: int = 2
    max_upload_bytes: int = 25 * 1024 * 1024
    max_worker_threads: int = 6

    auth_mode: str = "optional"  # "optional" (local dev) | "required" (cloud multi-user)
    allow_self_signup: bool = True
    admin_api_key: SecretStr | None = None
    secrets_encryption_key: SecretStr | None = None
    github_oauth_client_id: str | None = None
    github_oauth_client_secret: SecretStr | None = None
    stripe_webhook_secret: SecretStr | None = None
    default_plan: str = "free"
    retention_days: int = 90
    rate_limit_per_min: int = 60
    upload_rate_limit_per_min: int = 10

    enable_sandbox_verify: bool = False
    sandbox_image: str = "stock-price-mlops-service:verify"
    sandbox_timeout_seconds: int = 60

    github_token: SecretStr | None = None
    github_repo: str | None = None
    github_base_branch: str = "main"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
