"""
e2e_tests/seed_demo.py — fills a dashboard with varied, realistic activity:
events of every pipeline type posted to the alert engine (some below
threshold, some duplicates) and operator decisions through the dashboard API.

    python e2e_tests/seed_demo.py <engine_url> <dashboard_backend_url> [admin_password]
"""

from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta, timezone

import httpx

CAMERAS = {
    "violence": ["yard_cam", "lobby_cam", "parking_cam"],
    "accident": ["gate_cam", "parking_cam"],
    "dog_attack": ["yard_cam", "park_cam"],
    "unauth_access": ["lobby_cam", "server_room"],
}


def main(engine: str, backend: str, password: str = "zaiguard-admin") -> None:
    rnd = random.Random(7)
    created = []
    now = datetime.now(timezone.utc)
    for i in range(60):
        pipeline = rnd.choice(list(CAMERAS))
        cam = rnd.choice(CAMERAS[pipeline])
        conf = round(rnd.uniform(0.35, 0.99), 3)
        ts = now - timedelta(minutes=rnd.randint(1, 60 * 24 * 6))
        r = httpx.post(f"{engine}/events", timeout=30, json={
            "pipeline": pipeline, "raw_confidence": conf, "camera_id": cam,
            "zone_id": rnd.choice(["default", "entrance", "parking", "restricted_high"]),
            "zone_label": cam.replace("_", " ").title(), "timestamp": ts.isoformat(),
            "involved_ids": [rnd.randint(1, 40)], "pipeline_features": {"source": "seed"},
        })
        r.raise_for_status()
        if r.json()["alert"]:
            created.append(r.json()["alert"]["alert_id"])
    c = httpx.Client(base_url=backend, timeout=30)
    c.post("/api/auth/login", json={"username": "admin", "password": password}).raise_for_status()
    # Confirm only: a dismissal teaches the engine to suppress similar alerts,
    # which would silently swallow events the UI tests post afterwards.
    for aid in created[: len(created) // 2]:
        c.post(f"/api/alerts/{aid}/feedback", json={"action": "confirm"})
    print(f"seeded {len(created)} alerts, reviewed {len(created) // 2}")


if __name__ == "__main__":
    main(*sys.argv[1:])
