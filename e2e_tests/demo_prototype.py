"""
e2e_tests/demo_prototype.py

Builds a self-contained prototype workspace (config/ + outputs/) that runs the
REAL Zaiguard-Prototype pipeline on the generated test video and reports to a
given alert engine. Used by the dashboard UI tests (and handy for demos):

    python e2e_tests/demo_prototype.py <workdir> <engine_url>

then run, from <workdir>:
    <prototype venv python> Zaiguard-Prototype/main.py --config <workdir>/config --no-preview

Point dashboard-backend at it with PROTOTYPE_DIR=<workdir>.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "e2e_tests" / "assets"


def build(workdir: Path, engine_url: str) -> Path:
    cfg = workdir / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    video = ASSETS / "scene_person_dog.mp4"
    thresholds = yaml.safe_load((ROOT / "Zaiguard-Prototype" / "config" / "thresholds.yaml").read_text(encoding="utf-8"))
    thresholds["thresholds"]["backbone_model"] = str(ASSETS / "yolo26s.onnx")
    thresholds["app"]["alert_output_dir"] = str(workdir / "outputs")
    thresholds["app"]["retention_days"] = 0   # never auto-delete during a test run
    thresholds["extensions"]["alert_engine"]["url"] = engine_url
    # unauth alerts every ~20 s per camera so the demo stays lively
    thresholds["thresholds"]["unauth_cooldown_s"] = 20.0
    thresholds["thresholds"]["unauth_global_cooldown_s"] = 20.0
    (cfg / "thresholds.yaml").write_text(yaml.safe_dump(thresholds), encoding="utf-8")
    # allow_fallback: false everywhere — tests must never fall back to a real
    # webcam on the machine running them (gate_cam is deliberately unreachable).
    (cfg / "cameras.yaml").write_text(yaml.safe_dump({"cameras": [
        {"camera_id": "lobby_cam", "label": "Lobby entrance", "source": str(video), "enabled": True,
         "fps_cap": 20, "width": 1280, "height": 720, "allow_fallback": False},
        {"camera_id": "yard_cam", "label": "Courtyard", "source": str(video), "enabled": True,
         "fps_cap": 20, "width": 1280, "height": 720, "allow_fallback": False},
        {"camera_id": "gate_cam", "label": "North gate", "source": "rtsp://127.0.0.1:1/unreachable",
         "enabled": True, "fps_cap": 15, "width": 1280, "height": 720, "allow_fallback": False},
    ]}), encoding="utf-8")
    (cfg / "schedules.yaml").write_text(yaml.safe_dump({"schedules": [
        {"camera_id": "lobby_cam", "label": "Lobby", "restricted": True, "allowed": []},
        {"camera_id": "yard_cam", "label": "Courtyard", "restricted": True,
         "allowed": [{"start": 7, "end": 9, "label": "Morning delivery"}]},
        {"camera_id": "gate_cam", "label": "North gate", "restricted": True,
         "allowed": [{"start": 8, "end": 20, "label": "Business hours"}]},
    ]}), encoding="utf-8")
    return cfg


if __name__ == "__main__":
    print(build(Path(sys.argv[1]).resolve(), sys.argv[2]))
