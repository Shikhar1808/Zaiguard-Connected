"""
run_system.py

Unified launcher for the ZaiGuard surveillance & alert system.
Allows starting:
1. Docker infrastructure (PostgreSQL, Redis, Qdrant)
2. ZaiGuard Alert Engine backend
3. Zaiguard Prototype edge video analytics
4. Standalone Dog Threat Detector
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def run_docker():
    print("Starting Docker infrastructure (PostgreSQL, Redis, Qdrant)...")
    subprocess.run(["docker", "compose", "up", "-d"], cwd="ZAIgaurd-alert-engine", check=True)
    print("Docker containers started successfully.")


def run_tests():
    print("\n--- Running Zaiguard-Prototype Test Suite ---")
    subprocess.run([r"Zaiguard-Prototype\.venv\Scripts\python.exe", "-m", "pytest", "tests/"], cwd="Zaiguard-Prototype")

    print("\n--- Running ZAIgaurd-alert-engine Test Suite ---")
    subprocess.run([r"ZAIgaurd-alert-engine\z_env\Scripts\python.exe", "-m", "pytest", "tests/test_tiering.py", "tests/test_threshold_gate.py"], cwd="ZAIgaurd-alert-engine")


def main():
    parser = argparse.ArgumentParser(description="ZaiGuard Ecosystem Launcher")
    parser.add_argument("--docker", action="store_true", help="Start Docker infrastructure")
    parser.add_argument("--test", action="store_true", help="Run full system test suites")
    parser.add_argument("--prototype", action="store_true", help="Launch Zaiguard-Prototype")
    parser.add_argument("--alert-engine", action="store_true", help="Launch ZaiGuard Alert Engine")
    args = parser.parse_args()

    if args.docker:
        run_docker()
    elif args.test:
        run_tests()
    elif args.alert_engine:
        print("Launching Alert Engine on http://localhost:8000...")
        subprocess.run([r"ZAIgaurd-alert-engine\z_env\Scripts\uvicorn.exe", "main:app", "--host", "0.0.0.0", "--port", "8000"], cwd="ZAIgaurd-alert-engine")
    elif args.prototype:
        print("Launching Zaiguard-Prototype video analytics...")
        subprocess.run([r"Zaiguard-Prototype\.venv\Scripts\python.exe", "main.py"], cwd="Zaiguard-Prototype")
    else:
        print("==================================================")
        print("🛡️  ZaiGuard Ecosystem Master Launcher")
        print("==================================================")
        print("Usage:")
        print("  python run_system.py --docker        # Start Postgres, Redis, Qdrant")
        print("  python run_system.py --alert-engine  # Start Alert Engine backend")
        print("  python run_system.py --prototype     # Start Edge Vision Pipeline")
        print("  python run_system.py --test          # Run all automated tests")
        print("==================================================")


if __name__ == "__main__":
    main()
