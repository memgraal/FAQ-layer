from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    ai_service_url: str = "http://127.0.0.1:8000"
    # Shared internal secret for Workbench -> AI service calls. The old name is
    # kept as a migration fallback for existing local environments.
    ai_service_admin_key: str = ""
    ai_admin_api_key: str = ""

    @property
    def effective_ai_service_admin_key(self) -> str:
        return self.ai_service_admin_key or self.ai_admin_api_key
    ai_api_timeout_seconds: float = Field(default=90, ge=1, le=300)
    api_rate_limit_max_requests: int = Field(default=120, ge=1, le=100_000)
    api_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    api_rate_limit_max_clients: int = Field(default=10_000, ge=10, le=1_000_000)
    database_url: str = "postgresql+asyncpg://faq:faq@127.0.0.1:5432/sss_faq"
    admin_api_key: str = ""
    allowed_origins: str = ""
    log_level: str = "INFO"
    analysis_min_new_questions: int = Field(default=50, ge=1)
    analysis_min_interval_hours: int = Field(default=24, ge=1)
    analysis_lock_minutes: int = Field(default=10, ge=2)
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_similarity_threshold: float = Field(default=0.82, ge=0.5, le=0.99)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_prefix="FAQ_",
    )

    @property
    def parsed_allowed_origins(self) -> list[str]:
        return [origin.strip().rstrip("/") for origin in self.allowed_origins.split(",") if origin.strip()]


settings = Settings()


def validate_security_configuration(config: Settings = settings) -> None:
    """Fail fast when an enabled administrative key is trivially guessable."""
    for name, value in (
        ("FAQ_ADMIN_API_KEY", config.admin_api_key),
        ("FAQ_AI_SERVICE_ADMIN_KEY", config.effective_ai_service_admin_key),
    ):
        if value and len(value) < 32:
            raise RuntimeError(f"{name} must contain at least 32 characters.")
