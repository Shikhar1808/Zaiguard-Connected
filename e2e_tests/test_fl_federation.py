"""
e2e_tests/test_fl_federation.py — Stage 5: real federated learning run.

Launches the real Flower coordinator and two client nodes exactly the way
run_system.py does (cwd = FL-Project) and checks:
  - all rounds aggregate and the processes exit cleanly
  - a global checkpoint is written per round
  - the live_buffer client trains on the prototype's fl_features.jsonl
  - the global model is exported into Zaiguard-Prototype/models/fl/
  - the Laptop-2 export package is complete and runnable

Runs in the FL-Project venv.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from _env import FL_DIR, PROTO_DIR

PORT = 18080
ROUNDS = 2
PROTO_BUFFER = PROTO_DIR / "outputs" / "fl_features.jsonl"
PROTO_EXPORT = PROTO_DIR / "models" / "fl" / "canine_threat_head.pt"
STRAY_DIR = FL_DIR / "Zaiguard-Prototype"   # where cwd-relative paths would land


def _spawn(args: list[str], log: Path) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, *args], cwd=FL_DIR,
                            stdout=open(log, "w", encoding="utf-8"),
                            stderr=subprocess.STDOUT,
                            env={"PYTHONIOENCODING": "utf-8", **__import__("os").environ})


@pytest.fixture(scope="module")
def federation(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fl")
    stray_existed = STRAY_DIR.exists()
    t0 = time.time()
    server = _spawn(["run_fl_server.py", "--port", str(PORT), "--rounds", str(ROUNDS),
                     "--min-clients", "2", "--checkpoints", str(tmp / "ckpt")],
                    tmp / "server.log")
    time.sleep(6)
    c1 = _spawn(["run_fl_client.py", "--server", f"127.0.0.1:{PORT}",
                 "--client-id", "e2e-mimic", "--epochs", "1"], tmp / "client_mimic.log")
    c2 = _spawn(["run_fl_client.py", "--server", f"127.0.0.1:{PORT}",
                 "--client-id", "e2e-live", "--epochs", "1", "--mode", "live_buffer"],
                tmp / "client_live.log")
    try:
        server.wait(timeout=300)
        for c in (c1, c2):
            c.wait(timeout=60)
    finally:
        for p in (server, c1, c2):
            if p.poll() is None:
                p.kill()
    logs = {n: (tmp / f"{n}.log").read_text(encoding="utf-8", errors="replace")
            for n in ("server", "client_mimic", "client_live")}
    yield {"tmp": tmp, "t0": t0, "logs": logs,
           "rc": {"server": server.returncode, "c1": c1.returncode, "c2": c2.returncode}}
    if not stray_existed and STRAY_DIR.exists():
        shutil.rmtree(STRAY_DIR, ignore_errors=True)


def test_federation_completes_all_rounds(federation):
    assert federation["rc"] == {"server": 0, "c1": 0, "c2": 0}, federation["logs"]["server"][-3000:]
    for r in range(1, ROUNDS + 1):
        assert f"Round {r} Aggregation Successful" in federation["logs"]["server"]


def test_global_checkpoint_written_per_round(federation):
    ckpt = federation["tmp"] / "ckpt"
    for r in range(1, ROUNDS + 1):
        assert (ckpt / f"global_threat_head_round_{r}.pt").exists()


def test_checkpoint_loads_into_canine_threat_head(federation):
    import torch
    sys.path.insert(0, str(FL_DIR))
    from src.fl.models import CanineThreatHead
    net = CanineThreatHead()
    net.load_state_dict(torch.load(federation["tmp"] / "ckpt" / f"global_threat_head_round_{ROUNDS}.pt"))
    out = net(torch.zeros(4, 8))
    assert tuple(out.shape) == (4, 2)


def test_live_buffer_client_uses_prototype_features(federation):
    if not PROTO_BUFFER.exists() or sum(1 for _ in open(PROTO_BUFFER)) < 10:
        pytest.skip("prototype fl_features.jsonl has <10 samples")
    log = federation["logs"]["client_live"]
    assert "Loading live surveillance buffer" in log, (
        "live_buffer client did not find Zaiguard-Prototype/outputs/fl_features.jsonl "
        "(path is resolved relative to the working directory) and silently fell back "
        "to the mimic engine:\n" + log[-1500:]
    )


def test_global_model_exported_to_prototype(federation):
    assert PROTO_EXPORT.exists() and PROTO_EXPORT.stat().st_mtime >= federation["t0"], (
        f"global model not exported to {PROTO_EXPORT}; "
        f"stray copy under FL-Project: {STRAY_DIR.exists()}"
    )


def test_laptop_export_package_is_complete_and_runnable(tmp_path):
    zip_path = FL_DIR / "zaiguard_fl_client_node.zip"
    existed = zip_path.exists()
    proc = subprocess.run([sys.executable, "export_laptop_package.py"], cwd=FL_DIR,
                          capture_output=True, text=True)
    try:
        assert proc.returncode == 0, proc.stderr
        assert "not found" not in proc.stdout, proc.stdout
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp_path)
        node = tmp_path / "zaiguard_fl_client"
        r = subprocess.run([sys.executable, "run_fl_client.py", "--help"], cwd=node,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
    finally:
        if not existed and zip_path.exists():
            zip_path.unlink()
