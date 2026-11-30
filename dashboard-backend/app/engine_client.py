"""Thin async client for the alert engine's HTTP API."""

from __future__ import annotations

import time

import httpx

from app.settings import Settings


class EngineError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


class EngineClient:
    def __init__(self, s: Settings) -> None:
        # The engine rejects POST /feedback and PUT /config/reload without the key.
        headers = {"X-API-Key": s.engine_api_key} if s.engine_api_key else {}
        self._http = httpx.AsyncClient(base_url=s.engine_url.rstrip("/"), timeout=10.0, headers=headers)

    async def close(self) -> None:
        await self._http.aclose()

    async def _call(self, method: str, path: str, **kw) -> dict:
        try:
            r = await self._http.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise EngineError(503, f"Alert engine unreachable: {exc}") from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise EngineError(r.status_code, str(detail))
        return r.json()

    async def health(self) -> dict:
        t0 = time.perf_counter()
        try:
            data = await self._call("GET", "/health")
            ok = True
        except EngineError as exc:
            data, ok = {"detail": exc.detail}, False
        return {"ok": ok, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), **data}

    async def feedback(self, alert_id: str, action: str, permanent: bool) -> dict:
        return await self._call("POST", "/feedback",
                                json={"alert_id": alert_id, "action": action, "permanent": permanent})

    async def config(self) -> dict:
        return await self._call("GET", "/config")

    async def reload_config(self) -> dict:
        return await self._call("PUT", "/config/reload")
