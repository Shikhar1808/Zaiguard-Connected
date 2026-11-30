"""
run_system.py

Unified launcher for the ZaiGuard surveillance, alert & federated learning system.
Allows starting:
1. Docker infrastructure (PostgreSQL, Redis, Qdrant)
2. ZaiGuard Alert Engine backend
3. Zaiguard Prototype edge video analytics
4. Federated Learning Coordinator Server (Laptop 1)
5. Federated Learning Client Node (Laptop 1 or Laptop 2)
6. Standalone FL Client package export (zip bundler for Laptop 2)
7. Full system automated test suites
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def get_python_exe(subproject: str, venv_dir: str = ".venv") -> str:
    """Resolve Python executable in subproject virtual environment or fallback."""
    base = Path(subproject) / venv_dir
    win_py = base / "Scripts" / "python.exe"
    unix_py = base / "bin" / "python"
    if win_py.exists():
        return str(win_py)
    if unix_py.exists():
        return str(unix_py)
    return sys.executable


def get_uvicorn_cmd(subproject: str, venv_dir: str = "z_env") -> list[str]:
    """Resolve uvicorn launcher command."""
    base = Path(subproject) / venv_dir
    win_uv = base / "Scripts" / "uvicorn.exe"
    unix_uv = base / "bin" / "uvicorn"
    if win_uv.exists():
        return [str(win_uv)]
    if unix_uv.exists():
        return [str(unix_uv)]
    return [get_python_exe(subproject, venv_dir), "-m", "uvicorn"]


def run_docker() -> None:
    print("Starting Docker infrastructure (PostgreSQL, Redis, Qdrant)...")
    subprocess.run(["docker", "compose", "up", "-d"], cwd="ZAIgaurd-alert-engine", check=True)
    print("Docker containers started successfully.")


def run_tests() -> None:
    proto_py = get_python_exe("Zaiguard-Prototype", ".venv")
    alert_py = get_python_exe("ZAIgaurd-alert-engine", "z_env")
    fl_py = get_python_exe("FL-Project", ".venv")

    print("\n--- Running Zaiguard-Prototype Test Suite ---")
    subprocess.run(
        [
            proto_py,
            "-m",
            "pytest",
            "tests/test_alert_engine_client.py",
            "tests/test_config_loader.py",
            "tests/test_dog_threat.py",
            "tests/test_unauth_access.py",
        ],
        cwd="Zaiguard-Prototype",
    )

    print("\n--- Running Federated Learning (FL-Project) Test Suite ---")
    subprocess.run([fl_py, "-m", "pytest", "tests/test_fl.py"], cwd="FL-Project")

    print("\n--- Running ZAIgaurd-alert-engine Core Rules Test Suite ---")
    subprocess.run(
        [alert_py, "-m", "pytest", "tests/test_tiering.py", "tests/test_threshold_gate.py"],
        cwd="ZAIgaurd-alert-engine",
    )


def run_fl_server(rounds: int | None = None, min_clients: int | None = None, port: int | None = None) -> None:
    print("Launching Federated Learning Coordinator Server...")
    py = get_python_exe("FL-Project", ".venv")
    cmd = [py, "run_fl_server.py"]
    if rounds is not None:
        cmd.extend(["--rounds", str(rounds)])
    if min_clients is not None:
        cmd.extend(["--min-clients", str(min_clients)])
    if port is not None:
        cmd.extend(["--port", str(port)])
    subprocess.run(cmd, cwd="FL-Project")


def run_fl_client(
    server: str = "127.0.0.1:8080",
    client_id: str | None = None,
    mode: str = "mimic",
) -> None:
    print(f"Launching Federated Learning Client Node (target: {server})...")
    py = get_python_exe("FL-Project", ".venv")
    cmd = [py, "run_fl_client.py", "--server", server, "--mode", mode]
    if client_id:
        cmd.extend(["--client-id", client_id])
    subprocess.run(cmd, cwd="FL-Project")


def run_dashboard() -> None:
    """Dashboard backend (FastAPI :8100) + frontend (Next.js :3000). Ctrl+C stops both."""
    import time

    backend_py = get_python_exe("dashboard-backend", ".venv")
    front = Path("dashboard-frontend")
    if not (front / "node_modules").exists():
        print("Installing dashboard frontend dependencies (first run)...")
        subprocess.run(["npm", "install", "--no-audit", "--no-fund"], cwd=front, check=True, shell=sys.platform == "win32")
    if not (front / ".next" / "BUILD_ID").exists():
        print("Building dashboard frontend (first run)...")
        subprocess.run(["node", "node_modules/next/dist/bin/next", "build"], cwd=front, check=True)
    print("Starting dashboard backend on http://localhost:8100 ...")
    backend = subprocess.Popen([backend_py, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8100"],
                               cwd="dashboard-backend")
    print("Starting dashboard frontend on http://localhost:3000 ...")
    frontend = subprocess.Popen(["node", "node_modules/next/dist/bin/next", "start", "-p", "3000"], cwd=front)
    print("Dashboard: http://localhost:3000  (sign in with ADMIN_USERNAME / ADMIN_PASSWORD from dashboard-backend/.env)")
    try:
        while backend.poll() is None and frontend.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in (frontend, backend):
            if p.poll() is None:
                p.terminate()


def run_fl_export() -> None:
    print("Exporting standalone FL Client package for Laptop 2...")
    py = get_python_exe("FL-Project", ".venv")
    subprocess.run([py, "export_laptop_package.py"], cwd="FL-Project")


def main() -> None:
    parser = argparse.ArgumentParser(description="ZaiGuard Ecosystem Master Launcher")
    
    # Core system flags
    parser.add_argument("--docker", action="store_true", help="Start Docker infrastructure (PostgreSQL, Redis, Qdrant)")
    parser.add_argument("--alert-engine", action="store_true", help="Launch ZaiGuard Alert Engine backend")
    parser.add_argument("--prototype", action="store_true", help="Launch Zaiguard-Prototype edge video analytics")
    parser.add_argument("--no-preview", action="store_true", help="Run Prototype in headless mode without GUI preview")
    parser.add_argument("--test", action="store_true", help="Run automated test suites across all subprojects")
    parser.add_argument("--dashboard", action="store_true", help="Launch the operator dashboard (backend :8100 + frontend :3000)")

    # Federated Learning flags
    parser.add_argument("--fl-server", action="store_true", help="Launch FL Coordinator Server on Laptop 1")
    parser.add_argument("--fl-client", action="store_true", help="Launch FL Client Node")
    parser.add_argument("--fl-export", action="store_true", help="Export standalone FL Client zip package for Laptop 2")
    parser.add_argument("--fl-rounds", type=int, default=None, help="Number of federated learning rounds (for --fl-server)")
    parser.add_argument("--fl-min-clients", type=int, default=None, help="Minimum fit clients required (for --fl-server)")
    parser.add_argument("--fl-port", type=int, default=None, help="Port for FL server coordinator (for --fl-server)")
    parser.add_argument("--fl-server-addr", default="127.0.0.1:8080", help="FL Server address IP:port (for --fl-client)")
    parser.add_argument("--fl-client-id", default=None, help="Client identifier, e.g. laptop-01 (for --fl-client)")
    parser.add_argument("--fl-mode", default="mimic", choices=["mimic", "local_dataset", "live_buffer"], help="Data ingestion mode (for --fl-client)")

    args = parser.parse_args()

    if args.docker:
        run_docker()
    elif args.alert_engine:
        print("Launching Alert Engine on http://localhost:8000...")
        cmd = get_uvicorn_cmd("ZAIgaurd-alert-engine", "z_env") + ["main:app", "--host", "0.0.0.0", "--port", "8000"]
        subprocess.run(cmd, cwd="ZAIgaurd-alert-engine")
    elif args.prototype:
        print("Launching Zaiguard-Prototype video analytics...")
        py = get_python_exe("Zaiguard-Prototype", ".venv")
        cmd = [py, "main.py"]
        if args.no_preview:
            cmd.append("--no-preview")
        subprocess.run(cmd, cwd="Zaiguard-Prototype")
    elif args.dashboard:
        run_dashboard()
    elif args.fl_server:
        run_fl_server(rounds=args.fl_rounds, min_clients=args.fl_min_clients, port=args.fl_port)
    elif args.fl_client:
        run_fl_client(server=args.fl_server_addr, client_id=args.fl_client_id, mode=args.fl_mode)
    elif args.fl_export:
        run_fl_export()
    elif args.test:
        run_tests()
    else:
        print("==================================================")
        print("[ZaiGuard] Ecosystem Master Launcher")
        print("==================================================")
        print("Usage:")
        print("  python run_system.py --docker                 # Start Postgres, Redis, Qdrant")
        print("  python run_system.py --alert-engine           # Start Alert Engine backend")
        print("  python run_system.py --prototype              # Start Edge Vision Pipeline")
        print("  python run_system.py --prototype --no-preview # Start Edge Vision headless")
        print("  python run_system.py --dashboard              # Start operator dashboard (http://localhost:3000)")
        print("  python run_system.py --fl-server              # Start FL Coordinator Server")
        print("  python run_system.py --fl-client              # Start FL Client Node")
        print("  python run_system.py --fl-export              # Package FL node zip for Laptop 2")
        print("  python run_system.py --test                   # Quick unit tests")
        print("  python run_all_tests.py                       # Full end-to-end test suite (all stages)")
        print("==================================================")


if __name__ == "__main__":
    main()
