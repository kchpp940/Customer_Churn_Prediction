import os
from pathlib import Path
from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DB_", env_file=".env", extra="ignore")

    user: str = Field(default="user", description="Database username")
    password: str = Field(default="password", description="Database password")
    host: str = Field(default="postgres", description="Database host")
    port: int = Field(default=5432, description="Database port")
    name: str = Field(default="churn_db", description="Database name")

    @property
    def url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


class APISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="API_", env_file=".env", extra="ignore")

    host: str = Field(default="0.0.0.0", description="API server host")
    port: int = Field(default=8000, description="API server port")
    url: str = Field(default="http://backend:8000", description="Full API URL")

    @field_validator("url", mode="before")
    @classmethod
    def _default_url(cls, v: Optional[str], info) -> str:
        if v is not None:
            return v
        host = info.data.get("host", "backend")
        port = info.data.get("port", 8000)
        return f"http://{host}:{port}"


class PathSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_path: Path = Field(default=Path("model.pkl"), 
                              description="Path to the trained model file")
    reports_dir: Path = Field(default=Path("reports"), 
                             description="Directory for training reports")
    data_csv_path: Path = Field(default=Path("data/Telco-Customer-Churn.csv"),
                        description="Path to the raw data CSV file")

    @field_validator("model_path", "reports_dir", "data_csv_path", mode="before")
    @classmethod
    def _resolve_path(cls, v):
        if isinstance(v, str):
            p = Path(v)
        else:
            p = v
        return p


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = Field(default="production", description="Runtime environment")
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    api: APISettings = Field(default_factory=APISettings)
    paths: PathSettings = Field(default_factory=PathSettings)


@lru_cache
def get_settings() -> Settings:
    env = os.getenv("ENVIRONMENT", "production")
    return Settings(environment=env)
