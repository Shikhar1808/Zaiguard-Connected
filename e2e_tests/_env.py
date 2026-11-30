"""
e2e_tests/_env.py

Shared locations and ports for the end-to-end suite. Standard library only,
so it can be imported from any of the project's virtualenvs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
E2E_DIR = ROOT / "e2e_tests"

ENGINE_DIR = ROOT / "ZAIgaurd-alert-engine"
PROTO_DIR = ROOT / "Zaiguard-Prototype"
FL_DIR = ROOT / "FL-Project"
DOG_DIR = ROOT / "dog-threat-detector-main"


def venv_python(project_dir: Path, venv: str) -> Path:
    win = project_dir / venv / "Scripts" / "python.exe"
    return win if win.exists() else project_dir / venv / "bin" / "python"


ENGINE_PY = venv_python(ENGINE_DIR, "z_env")
PROTO_PY = venv_python(PROTO_DIR, ".venv")
FL_PY = venv_python(FL_DIR, ".venv")
DOG_PY = venv_python(DOG_DIR, ".venv")

DASH_BACKEND_DIR = ROOT / "dashboard-backend"
DASH_FRONTEND_DIR = ROOT / "dashboard-frontend"
DASH_BACKEND_PY = venv_python(DASH_BACKEND_DIR, ".venv")
DASH_BACKEND_PORT = 18100
DASH_FRONTEND_PORT = 3100

# Isolated e2e infrastructure (see docker-compose.e2e.yml)
COMPOSE_FILE = E2E_DIR / "docker-compose.e2e.yml"
COMPOSE_PROJECT = "zaiguard_e2e"
PG_PORT = 55433
REDIS_PORT = 56381
QDRANT_PORT = 56333
QDRANT_URL = f"http://127.0.0.1:{QDRANT_PORT}"
ENGINE_PORT = int(os.environ.get("E2E_ENGINE_PORT", "18000"))
ENGINE_URL = f"http://127.0.0.1:{ENGINE_PORT}"

# Environment that points the alert engine at the e2e infrastructure.
ENGINE_ENV = {
    "POSTGRES_HOST": "127.0.0.1",
    "POSTGRES_PORT": str(PG_PORT),
    "POSTGRES_USER": "zaiguard",
    "POSTGRES_PASSWORD": "zaiguard_dev",
    "POSTGRES_DB": "zaiguard",
    "REDIS_HOST": "127.0.0.1",
    "REDIS_PORT": str(REDIS_PORT),
    "QDRANT_HOST": "127.0.0.1",
    "QDRANT_PORT": str(QDRANT_PORT),
    "CONFIG_CACHE_TTL_SECONDS": "60",
    "API_KEY": "",   # isolated stack runs without auth (env beats the engine's .env)
    "PYTHONIOENCODING": "utf-8",
}


def add_to_path(*dirs: Path) -> None:
    for d in dirs:
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
