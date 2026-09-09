"""
src/fl/mimic.py

Mimic & Simulation Engine for Edge Nodes.
Synthesizes realistic non-IID canine behavioral distributions based on empirical benchmarks from dog-threat-detector-main.
Computes authentic PyTorch forward & backward passes, gradient updates, and Flower serialization arrays.
"""

from __future__ import annotations

import math
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.fl.dataset import create_dataloaders
from src.fl.models import CanineThreatHead, evaluate_head, get_parameters, set_parameters, train_epoch


class EdgeMimicEngine:
    """
    Generates non-IID canine behavioral feature vectors and runs local PyTorch training.
    """

    def __init__(self, client_id: str | int = 0, num_samples: int = 150, seed: int = 42) -> None:
        self.client_id = str(client_id)
        # Parse client index for deterministic domain shifts
        digits = "".join(filter(str.isdigit, str(client_id)))
        self.node_idx = int(digits) if digits else 0
        self.num_samples = num_samples
        self.seed = seed + self.node_idx * 17
        self.rng = np.random.default_rng(self.seed)

    def generate_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic 8-dimensional feature vectors based on empirical benchmarks.
        Shards behavior according to node role:
          - Node 0 / Laptop 1: High lunges / outdoor camera (Higher proportion of aggressive threats)
          - Node 1 / Laptop 2: Playful / false positive challenge (High overlap, but low thrashing variance)
          - Node 2 / Laptop 3: Low light / distant camera (Smaller bbox areas, lower detection confidence)
        """
        n = self.num_samples
        features = np.zeros((n, 8), dtype=np.float32)
        labels = np.zeros(n, dtype=np.int64)

        # Ratio of threats based on node profile
        if self.node_idx % 3 == 0:
            threat_ratio = 0.50   # High-threat outdoor post
        elif self.node_idx % 3 == 1:
            threat_ratio = 0.25   # Park / playful false alarm heavy
        else:
            threat_ratio = 0.35   # Standard perimeter

        num_threats = int(n * threat_ratio)
        num_benign = n - num_threats

        # Threat features (Class 1)
        # 0: max_accel (~14.0 px/frame^2, above 10.0 threshold)
        accel_t = self.rng.normal(14.0, 2.5, num_threats).clip(10.0, 30.0)
        # 1: ar_var (~0.05, above 0.03 thrashing threshold)
        ar_var_t = self.rng.normal(0.055, 0.015, num_threats).clip(0.03, 0.15)
        # 2: overlap (1.0)
        overlap_t = np.ones(num_threats, dtype=np.float32)
        # 3: dog_area_norm (~0.15)
        area_t = self.rng.normal(0.15, 0.05, num_threats).clip(0.05, 0.40)
        # 4: person_dist_norm (< 0.15)
        dist_t = self.rng.normal(0.08, 0.04, num_threats).clip(0.01, 0.25)
        # 5: dog_conf (~0.88)
        d_conf_t = self.rng.normal(0.88, 0.05, num_threats).clip(0.60, 0.99)
        # 6: person_conf (~0.85)
        p_conf_t = self.rng.normal(0.85, 0.06, num_threats).clip(0.60, 0.99)
        # 7: motion_energy
        energy_t = accel_t * (1.0 + ar_var_t * 10.0)

        # Benign features (Class 0)
        # 0: max_accel (~3.5 px/frame^2, calm walking)
        accel_b = self.rng.normal(3.5, 1.8, num_benign).clip(0.5, 9.5)
        # 1: ar_var (~0.008, stable body shape)
        ar_var_b = self.rng.normal(0.008, 0.004, num_benign).clip(0.001, 0.025)
        # 2: overlap (Mostly 0.0, occasional 1.0 for playful dogs)
        overlap_b = self.rng.choice([0.0, 1.0], size=num_benign, p=[0.75, 0.25])
        # 3: dog_area_norm
        area_b = self.rng.normal(0.12, 0.04, num_benign).clip(0.03, 0.35)
        # 4: person_dist_norm (> 0.25)
        dist_b = self.rng.normal(0.45, 0.15, num_benign).clip(0.10, 0.90)
        # 5: dog_conf
        d_conf_b = self.rng.normal(0.82, 0.08, num_benign).clip(0.50, 0.95)
        # 6: person_conf
        p_conf_b = self.rng.normal(0.78, 0.10, num_benign).clip(0.40, 0.95)
        # 7: motion_energy
        energy_b = accel_b * (1.0 + ar_var_b * 10.0)

        # Combine
        features[:num_threats, 0] = accel_t
        features[:num_threats, 1] = ar_var_t
        features[:num_threats, 2] = overlap_t
        features[:num_threats, 3] = area_t
        features[:num_threats, 4] = dist_t
        features[:num_threats, 5] = d_conf_t
        features[:num_threats, 6] = p_conf_t
        features[:num_threats, 7] = energy_t
        labels[:num_threats] = 1

        features[num_threats:, 0] = accel_b
        features[num_threats:, 1] = ar_var_b
        features[num_threats:, 2] = overlap_b
        features[num_threats:, 3] = area_b
        features[num_threats:, 4] = dist_b
        features[num_threats:, 5] = d_conf_b
        features[num_threats:, 6] = p_conf_b
        features[num_threats:, 7] = energy_b
        labels[num_threats:] = 0

        # Shuffle
        perm = self.rng.permutation(n)
        return features[perm], labels[perm]

    def run_local_training(
        self,
        parameters: list[np.ndarray],
        epochs: int = 3,
        lr: float = 0.001,
        batch_size: int = 16,
        device: str = "cpu",
    ) -> Tuple[list[np.ndarray], int, dict[str, float]]:
        """
        Execute real PyTorch local training epochs on the synthesized edge distribution.
        Returns (updated_parameters, num_samples, metrics).
        """
        dev = torch.device(device)
        features, labels = self.generate_features()

        # 80/20 train/val
        split = int(len(labels) * 0.8)
        train_x, val_x = features[:split], features[split:]
        train_y, val_y = labels[:split], labels[split:]

        train_loader, val_loader = create_dataloaders(train_x, train_y, val_x, val_y, batch_size=batch_size)

        net = CanineThreatHead().to(dev)
        set_parameters(net, parameters)

        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        last_loss, last_acc = 0.0, 0.0
        for _ in range(epochs):
            last_loss, last_acc = train_epoch(net, train_loader, optimizer, criterion, dev)

        val_loss, val_acc, val_f1 = evaluate_head(net, val_loader, criterion, dev)

        updated_params = get_parameters(net)
        metrics = {
            "train_loss": round(float(last_loss), 4),
            "train_acc": round(float(last_acc), 4),
            "val_loss": round(float(val_loss), 4),
            "val_acc": round(float(val_acc), 4),
            "val_f1": round(float(val_f1), 4),
        }

        return updated_params, len(train_x), metrics
