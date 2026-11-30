"""
Dashboard backend settings — environment / .env driven, defaults match the repo.
"""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8",
                                      case_sensitive=False, extra="ignore")

    postgres_host: str = "localhost"
    postgres_port: int = 5433
    postgres_user: str = "zaiguard"
    postgres_password: str = "zaiguard_dev"
    postgres_db: str = "zaiguard"

    engine_url: str = "http://127.0.0.1:8000"
    engine_api_key: str = ""        # = API_KEY in ZAIgaurd-alert-engine/.env (sent as X-API-Key)
    prototype_dir: Path = REPO_ROOT / "Zaiguard-Prototype"

    admin_username: str = "admin"
    admin_password: str = "zaiguard-admin"
    jwt_secret: str = ""
    session_hours: int = 12
    cookie_name: str = "zg_session"
    cookie_secure: bool = False

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    status_stale_after_s: float = 10.0

    @property
    def prototype_outputs(self) -> Path:
        return self.prototype_dir / "outputs"

    @property
    def prototype_config(self) -> Path:
        return self.prototype_dir / "config"

    @property
    def fl_model_path(self) -> Path:
        return self.prototype_dir / "models" / "fl" / "canine_threat_head.pt"

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def signing_key(self) -> str:
        if self.jwt_secret:
            return self.jwt_secret
        key_file = BACKEND_DIR / ".secret_key"
        if not key_file.exists():
            key_file.write_text(secrets.token_urlsafe(48), encoding="utf-8")
        return key_file.read_text(encoding="utf-8").strip()


@lru_cache
def get_settings() -> Settings:
    return Settings()
