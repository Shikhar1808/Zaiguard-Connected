"""
run_all_tests.py

One-command test suite for the whole ZaiGuard project.

Stage 1  unit          each module's own pytest suite, in its own venv
                         (Zaiguard-Prototype, FL-Project)
Stage 2  contract      producer payloads (real prototype + dog detector code)
                         vs the alert engine's input schema and seed config
Stage 3  engine        isolated Postgres/Redis/Qdrant (fresh, throwaway) +
                         live alert engine: the engine's own pytest suite and
                         e2e_tests/test_engine_api.py
Stage 4  cross-module  prototype classifier -> dedup -> Alerter -> engine,
                         and the dog detector's dispatch -> engine
Stage 5  federation    real Flower server + 2 clients (mimic + live_buffer),
                         checkpoints, export to prototype, Laptop-2 package
Stage 6  live video    backbone vs YOLO26s/YOLO11s; prototype main.py on a
                         real video with a real model -> engine
Stage 7  dog CLI       detect_threat.py on the video -> engine
Stage 8  dashboard API dashboard-backend: auth, alerts, analytics, settings, live WebSocket
Stage 9  dashboard UI  TypeScript check + Vitest unit/component tests   (also in --quick)
Stage 10 dashboard e2e real prototype on video + backend + production frontend, Playwright
                         in a real browser (live alerts, review, settings, a11y, dark mode)

Usage:
    python run_all_tests.py              # all stages
    python run_all_tests.py --quick      # stages 1-2 only (no Docker)
    python run_all_tests.py --keep-infra # leave e2e containers + engine running

The e2e infrastructure uses its own containers and ports
(see e2e_tests/docker-compose.e2e.yml) and never touches your dev databases.
Logs and JUnit reports: e2e_tests/reports/
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "e2e_tests"))

from _env import (  # noqa: E402
    COMPOSE_FILE, COMPOSE_PROJECT, DASH_BACKEND_DIR, DASH_BACKEND_PORT, DASH_BACKEND_PY,
    DASH_FRONTEND_DIR, DASH_FRONTEND_PORT, DOG_PY, E2E_DIR, ENGINE_DIR, ENGINE_ENV, ENGINE_PORT,
    ENGINE_PY, ENGINE_URL, FL_DIR, FL_PY, PROTO_DIR, PROTO_PY, QDRANT_URL,
)

REPORTS = E2E_DIR / "reports"
results: list[tuple[str, str, str]] = []   # (stage, status, detail)


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n  {text}\n{'=' * 78}", flush=True)


def junit_counts(xml_path: Path) -> str:
    try:
        root = ET.parse(xml_path).getroot()
        suites = [root] if root.tag == "testsuite" else list(root)
        t = sum(int(s.get("tests", 0)) for s in suites)
        f = sum(int(s.get("failures", 0)) for s in suites)
        e = sum(int(s.get("errors", 0)) for s in suites)
        sk = sum(int(s.get("skipped", 0)) for s in suites)
        return f"{t - f - e - sk} passed, {f} failed, {e} errors, {sk} skipped"
    except Exception:
        return "no junit report"


def run_pytest(name: str, python: Path, cwd: Path, args: list[str],
               env_extra: dict | None = None) -> bool:
    banner(name)
    if not python.exists():
        results.append((name, "SKIP", f"venv missing: {python}"))
        print(f"SKIPPED — {python} not found")
        return False
    REPORTS.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    xml, logf = REPORTS / f"{slug}.xml", REPORTS / f"{slug}.log"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", **(env_extra or {})}
    cmd = [str(python), "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider",
           f"--junitxml={xml}", *args]
    with open(logf, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace")
        fh.write(proc.stdout)
    tail = proc.stdout.strip().splitlines()[-25:]
    print("\n".join(tail))
    ok = proc.returncode == 0
    results.append((name, "PASS" if ok else "FAIL", junit_counts(xml)))
    return ok


def run_cmd(name: str, cmd: list[str], cwd: Path, junit: Path | None = None,
            env_extra: dict | None = None, timeout: int = 1800) -> bool:
    """Run any test command (npm tools etc.), record PASS/FAIL (+ JUnit counts)."""
    banner(name)
    REPORTS.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    logf = REPORTS / f"{slug}.log"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "FORCE_COLOR": "0", "NO_COLOR": "1", **(env_extra or {})}
    try:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)
        out, rc = proc.stdout, proc.returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        out, rc = f"{exc}", 1
    logf.write_text(out, encoding="utf-8")
    print("\n".join(out.strip().splitlines()[-25:]))
    ok = rc == 0
    results.append((name, "PASS" if ok else "FAIL",
                    junit_counts(junit) if junit and junit.exists() else ("ok" if ok else f"exit {rc}")))
    return ok


def wait_http(url: str, timeout: float, proc: subprocess.Popen | None = None) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status < 500:
                    return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def start(cmd: list[str], cwd: Path, env: dict, log_name: str) -> subprocess.Popen:
    REPORTS.mkdir(parents=True, exist_ok=True)
    fh = open(REPORTS / log_name, "w", encoding="utf-8")
    return subprocess.Popen(cmd, cwd=cwd, env={**os.environ, "PYTHONIOENCODING": "utf-8", **env},
                            stdout=fh, stderr=subprocess.STDOUT)


def stop(*procs: subprocess.Popen | None) -> None:
    for p in procs:
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


def frontend_unit() -> None:
    """Stage 9: TypeScript + Vitest (no services needed)."""
    if not (DASH_FRONTEND_DIR / "node_modules").exists():
        results.append(("Stage 9  Dashboard frontend unit (Vitest)", "SKIP", "run `npm install` in dashboard-frontend"))
        return
    run_cmd("Stage 9  Dashboard frontend typecheck", ["node", "node_modules/typescript/bin/tsc", "--noEmit"],
            DASH_FRONTEND_DIR)
    junit = REPORTS / "stage_9_vitest.xml"
    run_cmd("Stage 9  Dashboard frontend unit (Vitest)",
            ["node", "node_modules/vitest/vitest.mjs", "run", "--reporter=default", "--reporter=junit",
             f"--outputFile.junit={junit}"], DASH_FRONTEND_DIR, junit)


def dashboard_e2e() -> None:
    """Stage 10: real prototype on video + dashboard backend + production frontend + Playwright."""
    banner("Stage 10  start dashboard stack (prototype on video, backend, frontend)")
    if not (DASH_FRONTEND_DIR / "node_modules").exists() or not DASH_BACKEND_PY.exists():
        results.append(("Stage 10 Dashboard end-to-end (Playwright)", "SKIP", "dashboard dependencies not installed"))
        return
    if not run_cmd("Stage 10 Dashboard production build", ["node", "node_modules/next/dist/bin/next", "build"],
                   DASH_FRONTEND_DIR, env_extra={"NEXT_TELEMETRY_DISABLED": "1"}):
        return
    work = E2E_DIR / "reports" / "dashboard_demo"
    if work.exists():
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    subprocess.run([str(PROTO_PY), str(E2E_DIR / "demo_prototype.py"), str(work), ENGINE_URL], check=True,
                   capture_output=True)
    proto = backend = frontend = None
    backend_url = f"http://127.0.0.1:{DASH_BACKEND_PORT}"
    try:
        proto = start([str(PROTO_PY), str(PROTO_DIR / "main.py"), "--config", str(work / "config"), "--no-preview"],
                      work, {}, "dashboard_demo_prototype.log")
        backend = start([str(DASH_BACKEND_PY), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                         "--port", str(DASH_BACKEND_PORT)], DASH_BACKEND_DIR,
                        {"POSTGRES_HOST": "127.0.0.1", "POSTGRES_PORT": ENGINE_ENV["POSTGRES_PORT"],
                         "ENGINE_URL": ENGINE_URL, "PROTOTYPE_DIR": str(work), "ADMIN_PASSWORD": "zaiguard-admin"},
                        "dashboard_backend_server.log")
        frontend = start(["node", "node_modules/next/dist/bin/next", "start", "-p", str(DASH_FRONTEND_PORT)],
                         DASH_FRONTEND_DIR, {"BACKEND_URL": backend_url, "BACKEND_WS_PORT": str(DASH_BACKEND_PORT),
                                             "NEXT_TELEMETRY_DISABLED": "1"}, "dashboard_frontend_server.log")
        ok = wait_http(f"{backend_url}/api/health", 60, backend) and \
            wait_http(f"http://127.0.0.1:{DASH_FRONTEND_PORT}/login", 60, frontend)
        results.append(("Dashboard stack start", "PASS" if ok else "FAIL",
                        "backend + frontend healthy" if ok else "see dashboard_*_server.log"))
        if not ok:
            return
        subprocess.run([str(DASH_BACKEND_PY), str(E2E_DIR / "seed_demo.py"), ENGINE_URL, backend_url],
                       capture_output=True, text=True)
        deadline = time.time() + 120          # wait for a real evidence clip from the edge node
        while time.time() < deadline and not list((work / "outputs" / "clips").glob("*/*/clip.webm")):
            time.sleep(2)
        junit = REPORTS / "stage_10_playwright.xml"
        (DASH_FRONTEND_DIR / "e2e" / ".auth").mkdir(parents=True, exist_ok=True)
        run_cmd("Stage 10 Dashboard end-to-end (Playwright)",
                ["node", "node_modules/@playwright/test/cli.js", "test", "--reporter=line,junit"],
                DASH_FRONTEND_DIR, junit,
                {"DASHBOARD_URL": f"http://localhost:{DASH_FRONTEND_PORT}", "ENGINE_URL": ENGINE_URL,
                 "PLAYWRIGHT_JUNIT_OUTPUT_NAME": str(junit), "PW_JUNIT": str(junit)})
    finally:
        stop(frontend, backend, proto)


# ── infrastructure ───────────────────────────────────────────────────────────

def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "compose", "-p", COMPOSE_PROJECT, "-f",
                           str(COMPOSE_FILE), *args], check=check,
                          capture_output=True, text=True)


def infra_up() -> bool:
    banner("Stage 3a  e2e infrastructure (fresh Postgres/Redis/Qdrant)")
    compose("down", "-v", check=False)
    up = compose("up", "-d", "--wait", "--wait-timeout", "120", check=False)
    pg_logs = subprocess.run(["docker", "logs", "zg_e2e_postgres"],
                             capture_output=True, text=True)
    init_errors = [l for l in (pg_logs.stdout + pg_logs.stderr).splitlines()
                   if "ERROR:" in l and "initdb" not in l.lower()]
    if init_errors:
        print("Postgres init errors from db/init/*.sql:")
        print("\n".join("  " + l for l in init_errors[:10]))
        results.append(("Fresh DB init (db/init SQL)", "FAIL", init_errors[0][-110:]))
    else:
        results.append(("Fresh DB init (db/init SQL)", "PASS", "schemas.sql + seed.sql applied cleanly"))
    if up.returncode != 0:
        print(up.stdout, up.stderr)
        results.append(("Infrastructure up", "FAIL", "docker compose up failed (see above)"))
        return False
    print("Containers healthy.")
    return True


def engine_up() -> subprocess.Popen | None:
    banner(f"Stage 3b  start alert engine on {ENGINE_URL}")
    if not ENGINE_PY.exists():
        results.append(("Alert engine start", "SKIP", f"venv missing: {ENGINE_PY}"))
        return None
    REPORTS.mkdir(parents=True, exist_ok=True)
    logf = open(REPORTS / "alert_engine_server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(ENGINE_PY), "-m", "uvicorn", "main:app", "--host", "127.0.0.1",
         "--port", str(ENGINE_PORT)],
        cwd=ENGINE_DIR, env={**os.environ, **ENGINE_ENV},
        stdout=logf, stderr=subprocess.STDOUT,
    )
    deadline = time.time() + 300   # first run downloads the embedding model
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"{ENGINE_URL}/health", timeout=3) as r:
                if r.status == 200:
                    print("Alert engine healthy.")
                    results.append(("Alert engine start", "PASS", "/health 200"))
                    return proc
        except Exception:
            pass
        time.sleep(2)
    logf.flush()
    tail = (REPORTS / "alert_engine_server.log").read_text(encoding="utf-8", errors="replace")
    print(tail[-3000:])
    results.append(("Alert engine start", "FAIL", "did not become healthy; see alert_engine_server.log"))
    proc.terminate()
    return None


def prepare_assets() -> bool:
    banner("Stage 6   prepare test assets (YOLO26s/YOLO11s ONNX export, test video)")
    proc = subprocess.run([str(PROTO_PY), str(E2E_DIR / "prepare_assets.py")],
                          cwd=E2E_DIR / "assets", capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    ok = proc.returncode == 0
    print("assets ready" if ok else (proc.stdout + proc.stderr)[-3000:])
    results.append(("Test assets (models + video)", "PASS" if ok else "FAIL",
                    "e2e_tests/assets/" if ok else "prepare_assets.py failed"))
    return ok


def teardown(engine: subprocess.Popen | None, keep: bool) -> None:
    if keep:
        print(f"\n--keep-infra: engine at {ENGINE_URL}, containers in project '{COMPOSE_PROJECT}'")
        return
    if engine and engine.poll() is None:
        engine.terminate()
        try:
            engine.wait(timeout=10)
        except subprocess.TimeoutExpired:
            engine.kill()
    compose("down", "-v", check=False)


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="unit + contract only (no Docker)")
    ap.add_argument("--keep-infra", action="store_true", help="do not stop engine/containers")
    args = ap.parse_args()

    run_pytest("Stage 1  Prototype unit tests", PROTO_PY, PROTO_DIR, ["tests"])
    run_pytest("Stage 1  FL-Project unit tests", FL_PY, FL_DIR, ["tests"])
    run_pytest("Stage 2  Contract tests", ENGINE_PY, E2E_DIR, ["test_contracts.py"])
    frontend_unit()

    if not args.quick:
        run_pytest("Stage 5  FL federation (server + 2 clients)", FL_PY, E2E_DIR,
                   ["test_fl_federation.py"])
        (E2E_DIR / "assets").mkdir(exist_ok=True)
        assets_ok = prepare_assets()
        if assets_ok:
            run_pytest("Stage 6  Backbone vs YOLO26s/YOLO11s", PROTO_PY, E2E_DIR,
                       ["test_backbone_models.py"])
        engine = None
        try:
            if infra_up():
                engine = engine_up()
                if engine:
                    run_pytest("Stage 3  Alert engine API integration", ENGINE_PY, E2E_DIR,
                               ["test_engine_api.py"], ENGINE_ENV)
                    run_pytest("Stage 4  Cross-module end-to-end", PROTO_PY, E2E_DIR,
                               ["test_cross_module.py"])
                    if assets_ok:
                        run_pytest("Stage 6  Prototype live on video -> engine", PROTO_PY,
                                   E2E_DIR, ["test_prototype_live.py"])
                        run_pytest("Stage 7  Dog detector CLI -> engine", DOG_PY, E2E_DIR,
                                   ["test_dog_detector_cli.py"])
                    run_pytest("Stage 8  Dashboard backend (API + live)", DASH_BACKEND_PY, DASH_BACKEND_DIR,
                               ["tests"], {"POSTGRES_HOST": "127.0.0.1", "POSTGRES_PORT": ENGINE_ENV["POSTGRES_PORT"],
                                           "ENGINE_URL": ENGINE_URL, "QDRANT_URL": QDRANT_URL})
                    if assets_ok:
                        dashboard_e2e()
                    # Runs last: its conftest deletes the Qdrant dismissed_alerts
                    # collection, which the live engine created at startup.
                    run_pytest("Stage 3  Alert engine own test suite", ENGINE_PY, ENGINE_DIR,
                               ["tests"], ENGINE_ENV)
        finally:
            teardown(engine, args.keep_infra)

    banner("SUMMARY")
    width = max(len(r[0]) for r in results)
    for name, status, detail in results:
        print(f"  [{status:4}] {name:<{width}}  {detail}")
    print(f"\nLogs and JUnit XML: {REPORTS}")
    return 0 if all(s != "FAIL" for _, s, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
