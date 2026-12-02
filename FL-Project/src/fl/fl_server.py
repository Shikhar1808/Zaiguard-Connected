"""
src/fl/fl_server.py

Flower Server implementation for Central Aggregator.
Configures FedAvg strategy across N clients, logs convergence metrics,
and saves global checkpoints after each round.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import flwr as fl
from flwr.common import Metrics, Parameters, Scalar, ndarrays_to_parameters, parameters_to_ndarrays
import numpy as np
import torch

from src.fl.models import CanineThreatHead, get_parameters, set_parameters

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] (%(name)s) %(message)s")
logger = logging.getLogger("ZaiguardFLServer")


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate evaluation metrics weighted by number of client samples."""
    accuracies = [num_examples * m["acc"] for num_examples, m in metrics if "acc" in m]
    f1_scores = [num_examples * m["f1"] for num_examples, m in metrics if "f1" in m]
    examples = [num_examples for num_examples, m in metrics if "acc" in m]

    total_examples = sum(examples) if examples else 1
    aggregated: Metrics = {
        "accuracy": sum(accuracies) / total_examples if accuracies else 0.0,
        "f1": sum(f1_scores) / total_examples if f1_scores else 0.0,
    }
    return aggregated


class SaveModelStrategy(fl.server.strategy.FedAvg):
    """
    Custom FedAvg strategy that persists model checkpoints after each aggregation round.
    Exports the latest global model to Zaiguard-Prototype for immediate hot-reloading.
    """

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        prototype_export_path: str = "Zaiguard-Prototype/models/fl/canine_threat_head.pt",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.prototype_export = Path(prototype_export_path)
        # A relative path means "inside the monorepo": resolve it from the repo
        # root, not the working directory (run_system.py launches the server
        # with cwd=FL-Project, where the relative path would point nowhere).
        repo_root = Path(__file__).resolve().parents[3]
        if not self.prototype_export.is_absolute() and (
            repo_root / self.prototype_export.parts[0]
        ).is_dir():
            self.prototype_export = repo_root / self.prototype_export
        self.prototype_export.parent.mkdir(parents=True, exist_ok=True)

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate fit results using FedAvg and save checkpoint."""
        aggregated_parameters, metrics = super().aggregate_fit(server_round, results, failures)

        if aggregated_parameters is not None:
            logger.info(">>> Round %d Aggregation Successful across %d clients <<<", server_round, len(results))

            # Convert parameters to PyTorch model and save
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            net = CanineThreatHead()
            set_parameters(net, ndarrays)

            # 1. Save numbered round checkpoint
            ckpt_path = self.checkpoint_dir / f"global_threat_head_round_{server_round}.pt"
            torch.save(net.state_dict(), ckpt_path)
            logger.info("Saved global checkpoint: %s", ckpt_path)

            # 2. Export to Zaiguard-Prototype for live hot-reloading
            try:
                torch.save(net.state_dict(), self.prototype_export)
                logger.info("Hot-reloaded global model to: %s", self.prototype_export)
            except Exception as e:
                logger.warning("Could not export to prototype path: %s", e)

        return aggregated_parameters, metrics


def start_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    num_rounds: int = 5,
    min_fit_clients: int = 2,
    min_available_clients: int = 2,
    checkpoint_dir: str = "checkpoints",
    prototype_export_path: str = "Zaiguard-Prototype/models/fl/canine_threat_head.pt",
) -> None:
    """Start the Flower FedAvg Server."""
    server_address = f"{host}:{port}"
    logger.info("=" * 65)
    logger.info("  ZAIGUARD FEDERATED LEARNING SERVER")
    logger.info("  Listening Address       : %s", server_address)
    logger.info("  Total Rounds            : %d", num_rounds)
    logger.info("  Required Clients (Fit)  : %d", min_fit_clients)
    logger.info("  Min Available Clients   : %d", min_available_clients)
    logger.info("  Checkpoint Directory    : %s", checkpoint_dir)
    logger.info("=" * 65)

    # Initial global model
    initial_net = CanineThreatHead()
    initial_parameters = ndarrays_to_parameters(get_parameters(initial_net))

    strategy = SaveModelStrategy(
        checkpoint_dir=checkpoint_dir,
        prototype_export_path=prototype_export_path,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_fit_clients,
        min_evaluate_clients=min_fit_clients,
        min_available_clients=min_available_clients,
        evaluate_metrics_aggregation_fn=weighted_average,
        initial_parameters=initial_parameters,
    )

    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )
