"""Validated runtime configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    """Read environment variables; secrets never enter model manifests."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str | None = None
    postgres_db: str = "pitchpulse"
    postgres_user: str = "pitchpulse"
    postgres_password: str = ""
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    admin_token: str = ""
    data_dir: Path = Path("data")
    artifact_dir: Path = Path("artifacts")
    http_timeout: float = Field(default=45, gt=0)
    scheduler_enabled: bool = False
    cors_origins: list[str] = ["http://localhost:3000"]
    log_level: str = "INFO"
    random_seed: int = 42

    @property
    def db_url(self) -> URL | str:
        """URL.create correctly escapes passwords containing URL characters."""
        return self.database_url or URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache
def get_settings() -> Settings:
    """Cache one configuration instance per process."""
    return Settings()
