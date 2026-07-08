"""Application configuration loaded from environment variables or a local .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings. Secrets are intentionally excluded from source control."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_env: str = "development"
    database_url: str = "sqlite:///./financial_safety.db"
    gemini_model: str = "gemini-3.5-flash"
    gemini_api_key: str | None = None
    openai_api_key: str | None = None


settings = Settings()
