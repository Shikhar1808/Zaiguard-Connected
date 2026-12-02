"""
pytest configuration — test data hygiene.

EVENT LOOP
----------
No custom event_loop fixture here anymore. Modern pytest-asyncio
(>=0.24) handles session-wide loop sharing natively via two ini
settings in pytest.ini:

    asyncio_default_fixture_loop_scope = session
    asyncio_default_test_loop_scope = session

These make every async test AND every async fixture in the session
share exactly one event loop. This is what fixes the Windows
"Future attached to a different loop" errors that occurred when a
custom event_loop fixture was only partially honored by some fixtures.

TEST DATA ISOLATION
-------------------
Tests write and delete rows, so they only ever use the throwaway e2e stack
(in-memory Postgres/Qdrant, own ports), never the one in .env. Start it from
the repo root:

    docker compose -p zaiguard_e2e -f e2e_tests/docker-compose.e2e.yml up -d --wait

Without it, pure-logic tests still run and database tests fail or skip; they
never fall back to the dev stack. pytest_configure() aborts the run if the
settings point anywhere else.
"""

import asyncio
import os

# Must run before config.settings is imported: tests use UTC hours and no auth
# (auth itself is covered in test_api.py). Env vars beat the .env file.
os.environ["SITE_UTC_OFFSET_MINUTES"] = "0"
os.environ["API_KEY"] = ""
# Same values as e2e_tests/_env.py ENGINE_ENV. Assigned, not setdefault: a
# POSTGRES_PORT already set in the shell must not redirect the tests.
_TEST_STACK = {
    "POSTGRES_HOST": "127.0.0.1", "POSTGRES_PORT": "55433",
    "POSTGRES_USER": "zaiguard", "POSTGRES_PASSWORD": "zaiguard_dev", "POSTGRES_DB": "zaiguard",
    "REDIS_HOST": "127.0.0.1", "REDIS_PORT": "56381", "REDIS_DB": "0",
    "QDRANT_HOST": "127.0.0.1", "QDRANT_PORT": "56333",
}
os.environ.update(_TEST_STACK)
os.environ["QDRANT_COLLECTION_DISMISSED"] = "test_dismissed_alerts"
os.environ["QDRANT_COLLECTION_CONFIRMED"] = "test_confirmed_alerts"

import pytest
import pytest_asyncio
from sqlalchemy import text


def pytest_configure(config):
    """Abort before any fixture or test can touch a store outside the test stack."""
    from config.settings import settings
    wrong = [k for k, v in _TEST_STACK.items() if str(getattr(settings, k.lower())) != v]
    if wrong:
        pytest.exit(f"Refusing to run: {', '.join(wrong)} not set to the isolated test stack", returncode=3)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def cleanup_test_rules():
    """
    Deletes CAM_* suppression rules before and after the session (isolated
    test stack only, see pytest_configure),
    and clears Qdrant dismissed_alerts so semantic suppression history
    from prior test runs does not affect new runs.
    Silently skips if Postgres or Qdrant is unreachable.
    """
    from config.database import db_session_scope
    from config.settings import settings
    from qdrant_client import AsyncQdrantClient

    async def _delete():
        try:
            async with db_session_scope() as session:
                await session.execute(
                    text("DELETE FROM suppression_rules WHERE camera_id LIKE 'CAM_%'")
                )
        except Exception:
            pass

        try:
            qclient = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
            await qclient.delete_collection(settings.qdrant_collection_dismissed)
            await qclient.close()
        except Exception:
            pass

    try:
        from config.database import engine
        from db.runtime_schema import ensure_runtime_schema
        await ensure_runtime_schema(engine)
    except Exception:
        pass

    await _delete()
    yield
    await _delete()