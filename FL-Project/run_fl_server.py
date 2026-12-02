"""
run_fl_server.py

One-click startup script for the ZaiGuard Federated Learning Server on Laptop 1.
Auto-detects local LAN IP address and prints connection commands for peer laptops.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import sys
import yaml

# Ensure FL-Project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.fl.fl_server import start_server


def get_local_ip() -> str:
    """Detect machine's primary local LAN IPv4 address."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Does not send actual traffic, routes to find local network interface
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def main() -> None:
    parser = argparse.ArgumentParser(description="ZaiGuard Federated Learning Server")
    parser.add_argument("--config", default="configs/fl_config.yaml", help="Path to config YAML")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface to bind (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Server port (default 8080)")
    parser.add_argument("--rounds", type=int, default=None, help="Number of federated rounds")
    parser.add_argument("--min-clients", type=int, default=None, help="Minimum clients required per round")
    parser.add_argument("--checkpoints", default="checkpoints", help="Directory to save model checkpoints")
    parser.add_argument("--export-path", default=None,
                        help="Where the edge model is written each round (default: config prototype_export_path)")
    args = parser.parse_args()

    # Load defaults from config if available
    cfg = {}
    cfg_path = Path(args.config)
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    server_cfg = cfg.get("server", {})
    num_rounds = args.rounds if args.rounds is not None else server_cfg.get("num_rounds", 5)
    min_clients = args.min_clients if args.min_clients is not None else server_cfg.get("min_fit_clients", 2)
    host = args.host or server_cfg.get("host", "0.0.0.0")
    port = args.port or server_cfg.get("port", 8080)
    ckpt_dir = args.checkpoints or server_cfg.get("checkpoint_dir", "checkpoints")

    local_ip = get_local_ip()

    print("*" * 75)
    print("  ZAIGUARD FEDERATED LEARNING COORDINATOR")
    print("*" * 75)
    print(f"  Local Machine LAN IP    : {local_ip}")
    print(f"  Listening Interface     : {host}:{port}")
    print(f"  Federated Rounds        : {num_rounds}")
    print(f"  Required Clients / Round: {min_clients}")
    print("*" * 75)
    print("  HOW TO CONNECT PEER LAPTOPS:")
    print(f"  Run this command on Laptop 2 (or any other client node):")
    print(f"  > python run_fl_client.py --server {local_ip}:{port} --client-id laptop-02")
    print()
    print(f"  To run a client locally on THIS laptop:")
    print(f"  > python run_fl_client.py --server 127.0.0.1:{port} --client-id laptop-01")
    print("*" * 75)
    print()

    start_server(
        host=host,
        port=port,
        num_rounds=num_rounds,
        min_fit_clients=min_clients,
        min_available_clients=min_clients,
        checkpoint_dir=ckpt_dir,
        prototype_export_path=args.export_path or server_cfg.get(
            "prototype_export_path", "Zaiguard-Prototype/models/fl/canine_threat_head.pt"),
    )


if __name__ == "__main__":
    main()
