"""
run_fl_client.py

One-click startup script for a ZaiGuard Federated Learning Client node.
Can run on Laptop 1 (localhost) or any remote Laptop (specifying Laptop 1's LAN IP).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import socket
import sys
import yaml

# Ensure FL-Project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.fl.fl_client import start_client


def main() -> None:
    parser = argparse.ArgumentParser(description="ZaiGuard Federated Learning Client")
    parser.add_argument("--config", default="configs/fl_config.yaml", help="Path to config YAML")
    parser.add_argument("--server", default="127.0.0.1:8080", help="Server address (e.g. 192.168.1.5:8080)")
    parser.add_argument("--client-id", default=None, help="Unique identifier for this client (e.g. laptop-01, laptop-02)")
    parser.add_argument("--mode", default="mimic", choices=["mimic", "local_dataset", "live_buffer"], help="Data mode")
    parser.add_argument("--data-dir", default=None, help="Directory containing local dataset or features")
    parser.add_argument("--epochs", type=int, default=None, help="Local training epochs per round")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for local training")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Compute device")
    parser.add_argument("--total-clients", type=int, default=2, help="Expected total clients for sharding")
    args = parser.parse_args()

    # Load defaults from config if available
    cfg = {}
    cfg_path = Path(args.config)
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    client_cfg = cfg.get("client", {})
    epochs = args.epochs or client_cfg.get("local_epochs", 3)
    batch_size = args.batch_size or client_cfg.get("batch_size", 16)
    lr = args.lr or client_cfg.get("lr", 0.001)
    device = args.device or client_cfg.get("device", "cpu")
    mode = args.mode or client_cfg.get("mode", "mimic")
    data_dir = args.data_dir or client_cfg.get("data_dir")
    total_clients = args.total_clients or client_cfg.get("total_clients", 2)

    # Auto-generate human-friendly client ID if not provided
    if not args.client_id:
        hostname = socket.gethostname().split(".")[0].lower()
        client_id = f"laptop_{hostname}"
    else:
        client_id = args.client_id

    print("=" * 65)
    print("  ZAIGUARD FEDERATED CLIENT NODE")
    print("=" * 65)
    print(f"  Client ID       : {client_id}")
    print(f"  Target Server   : {args.server}")
    print(f"  Operating Mode  : {mode}")
    print(f"  Local Data Dir  : {data_dir or 'None (using edge mimic generator)'}")
    print(f"  Local Epochs    : {epochs}")
    print(f"  Batch Size      : {batch_size}")
    print(f"  Learning Rate   : {lr}")
    print(f"  Compute Device  : {device}")
    print(f"  Platform OS     : {platform.system()} {platform.release()}")
    print("=" * 65)
    print()

    start_client(
        server_address=args.server,
        client_id=client_id,
        mode=mode,
        data_dir=data_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        total_clients=total_clients,
    )


if __name__ == "__main__":
    main()
