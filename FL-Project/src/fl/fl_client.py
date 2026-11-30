"""
src/fl/fl_client.py

Flower Client implementation for Edge Nodes (NumPyClient).
Connects to the Central Flower Server via gRPC, trains the local CanineThreatHead model, and returns weight updates.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple
import flwr as fl
import numpy as np
import torch
import torch.nn as nn

from src.fl.dataset import create_dataloaders, load_from_jsonl, load_from_yolo_dir, partition_dataset
from src.fl.mimic import EdgeMimicEngine
from src.fl.models import CanineThreatHead, evaluate_head, get_parameters, set_parameters, train_epoch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] (%(name)s) %(message)s")
logger = logging.getLogger("ZaiguardFLClient")

# Repo root when running inside the monorepo (FL-Project/src/fl/fl_client.py)
_REPO_ROOT = Path(__file__).resolve().parents[3]
_LIVE_BUFFER = Path("Zaiguard-Prototype/outputs/fl_features.jsonl")


def _live_buffer_path() -> Path:
    """Prototype feature buffer, whether launched from the repo root or FL-Project/."""
    in_repo = _REPO_ROOT / _LIVE_BUFFER
    return in_repo if in_repo.exists() else _LIVE_BUFFER


class ZaiguardFLClient(fl.client.NumPyClient):
    """
    Client node running on edge laptops.
    Subclasses Flower NumPyClient to handle distributed FedAvg rounds.
    """

    def __init__(
        self,
        client_id: str = "laptop_01",
        mode: str = "mimic",
        data_dir: str | Path | None = None,
        epochs: int = 3,
        batch_size: int = 16,
        lr: float = 0.001,
        device: str = "cpu",
        total_clients: int = 2,
    ) -> None:
        self.client_id = client_id
        self.mode = mode
        self.data_dir = Path(data_dir) if data_dir else None
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device(device)
        self.total_clients = total_clients

        self.net = CanineThreatHead().to(self.device)
        self.criterion = nn.CrossEntropyLoss()

        # Extract numerical index from client_id for partition sharding
        digits = "".join(filter(str.isdigit, str(client_id)))
        self.client_idx = int(digits) - 1 if digits and int(digits) > 0 else 0

        # Initialize mimic engine as fallback or primary if mode == mimic
        self.mimic_engine = EdgeMimicEngine(client_id=client_id, num_samples=150)

        logger.info(
            "Initialized FL Client '%s' | mode=%s | device=%s | data_dir=%s",
            client_id, mode, device, self.data_dir,
        )

    def _get_local_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load local data based on the configured mode."""
        features, labels = np.empty((0, 8), dtype=np.float32), np.empty((0,), dtype=np.int64)

        if self.mode == "local_dataset" and self.data_dir and self.data_dir.exists():
            # Check if YOLO format or JSONL format
            if (self.data_dir / "labels").exists() or list(self.data_dir.glob("*.txt")):
                logger.info("Parsing local YOLO dataset from %s", self.data_dir)
                features, labels = load_from_yolo_dir(self.data_dir)
            elif (self.data_dir / "features.jsonl").exists():
                logger.info("Loading feature vectors from %s/features.jsonl", self.data_dir)
                features, labels = load_from_jsonl(self.data_dir / "features.jsonl")
            elif self.data_dir.is_file() and self.data_dir.suffix == ".jsonl":
                features, labels = load_from_jsonl(self.data_dir)

        elif self.mode == "live_buffer":
            live_path = _live_buffer_path()
            if live_path.exists():
                logger.info("Loading live surveillance buffer from %s", live_path)
                features, labels = load_from_jsonl(live_path)

        # If data loaded, partition for this client
        if len(labels) >= 10:
            logger.info("Successfully loaded %d local samples; partitioning for client %d", len(labels), self.client_idx)
            return partition_dataset(features, labels, self.client_idx, self.total_clients, non_iid=True)

        # Fallback to Mimic Engine if no local data available
        logger.info("Using Edge Mimic Engine for client '%s'", self.client_id)
        f, l = self.mimic_engine.generate_features()
        split = int(len(l) * 0.8)
        return f[:split], l[:split], f[split:], l[split:]

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        """Return the current local model parameters."""
        return get_parameters(self.net)

    def fit(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """
        Train local model on edge data for this federated round.
        Called by Flower Server when round begins.
        """
        logger.info(">>> Round started on client '%s' <<<", self.client_id)
        set_parameters(self.net, parameters)

        epochs = int(config.get("local_epochs", self.epochs))
        batch_size = int(config.get("batch_size", self.batch_size))
        lr = float(config.get("lr", self.lr))

        train_x, train_y, val_x, val_y = self._get_local_data()
        train_loader, val_loader = create_dataloaders(train_x, train_y, val_x, val_y, batch_size=batch_size)

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)

        loss, acc = 0.0, 0.0
        for epoch in range(1, epochs + 1):
            loss, acc = train_epoch(self.net, train_loader, optimizer, self.criterion, self.device)
            logger.info("  Client '%s' | Epoch %d/%d: loss=%.4f acc=%.2f%%", self.client_id, epoch, epochs, loss, acc * 100)

        val_loss, val_acc, val_f1 = evaluate_head(self.net, val_loader, self.criterion, self.device)
        logger.info("  Client '%s' | Validation: val_loss=%.4f val_acc=%.2f%% val_f1=%.4f", self.client_id, val_loss, val_acc * 100, val_f1)

        updated_parameters = get_parameters(self.net)
        metrics = {
            "client_id": self.client_id,
            "train_loss": round(float(loss), 4),
            "train_acc": round(float(acc), 4),
            "val_loss": round(float(val_loss), 4),
            "val_acc": round(float(val_acc), 4),
            "val_f1": round(float(val_f1), 4),
        }

        logger.info(">>> Round completed on client '%s' — transmitting updates to server <<<", self.client_id)
        return updated_parameters, len(train_x), metrics

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[float, int, Dict[str, Any]]:
        """Evaluate current global parameters on client's local validation split."""
        set_parameters(self.net, parameters)

        _, _, val_x, val_y = self._get_local_data()
        val_loader = create_dataloaders(val_x, val_y, val_x, val_y, batch_size=self.batch_size)[1]

        val_loss, val_acc, val_f1 = evaluate_head(self.net, val_loader, self.criterion, self.device)
        logger.info("Global Evaluation on client '%s': loss=%.4f acc=%.2f%% f1=%.4f", self.client_id, val_loss, val_acc * 100, val_f1)

        return float(val_loss), len(val_x), {"acc": float(val_acc), "f1": float(val_f1)}


def start_client(
    server_address: str = "127.0.0.1:8080",
    client_id: str = "laptop_01",
    mode: str = "mimic",
    data_dir: str | Path | None = None,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 0.001,
    device: str = "cpu",
    total_clients: int = 2,
) -> None:
    """Launch Flower NumPy client connected to the specified server address."""
    client = ZaiguardFLClient(
        client_id=client_id,
        mode=mode,
        data_dir=data_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        total_clients=total_clients,
    )
    logger.info("Connecting to Flower Server at %s...", server_address)
    fl.client.start_client(server_address=server_address, client=client.to_client())
