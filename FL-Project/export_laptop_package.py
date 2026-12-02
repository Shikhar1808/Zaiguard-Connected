"""
export_laptop_package.py

Bundles client scripts, configs, and minimal requirements into a lightweight
zip package (zaiguard_fl_client_node.zip) ready to copy to Laptop 2, Laptop 3, etc.
"""

from __future__ import annotations

import os
from pathlib import Path
import zipfile

FL_ROOT = Path(__file__).resolve().parent
OUTPUT_ZIP = FL_ROOT / "zaiguard_fl_client_node.zip"

INCLUDED_ITEMS = [
    "run_fl_client.py",
    "configs/fl_config.yaml",
    "src/__init__.py",
    "src/fl/__init__.py",
    "src/fl/fl_client.py",
    "src/fl/models.py",
    "src/fl/dataset.py",
    "src/fl/mimic.py",
    "requirements_client.txt",
    "start_node.bat",
]

CLIENT_REQUIREMENTS = """flwr>=1.32.0
torch>=2.0.0
numpy>=1.24.0
pyyaml>=6.0
requests>=2.28.0
"""

START_NODE_BAT = """@echo off
echo Starting ZaiGuard FL Client Node...
set /p SERVER_IP="Enter Coordinator Server IP [e.g. 192.168.1.5:8080]: "
set /p NODE_ID="Enter Client ID [e.g. laptop-02]: "
python run_fl_client.py --server %SERVER_IP% --client-id %NODE_ID%
pause
"""


def main() -> None:
    print(f"Creating export package at: {OUTPUT_ZIP}...")

    # Write temporary requirements_client.txt and start_node.bat
    req_path = FL_ROOT / "requirements_client.txt"
    bat_path = FL_ROOT / "start_node.bat"

    req_path.write_text(CLIENT_REQUIREMENTS, encoding="utf-8")
    bat_path.write_text(START_NODE_BAT, encoding="utf-8")

    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel_path in INCLUDED_ITEMS:
            full_path = FL_ROOT / rel_path
            if full_path.exists():
                zf.write(full_path, arcname=f"zaiguard_fl_client/{rel_path}")
                print(f"  + Added: {rel_path}")
            else:
                print(f"  ! Warning: {rel_path} not found")

    # Clean up generated helpers in source dir
    if req_path.exists():
        req_path.unlink()
    if bat_path.exists():
        bat_path.unlink()

    size_kb = OUTPUT_ZIP.stat().st_size / 1024.0
    print(f"\n[SUCCESS] Package successfully created: {OUTPUT_ZIP} ({size_kb:.1f} KB)")
    print("Simply copy this zip file to your 2nd laptop, extract it, and run start_node.bat!")


if __name__ == "__main__":
    main()
