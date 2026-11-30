"""
src/fl/models.py

PyTorch Canine Behavioral Threat Head Architecture and Flower Serialization Utilities.
"""

from __future__ import annotations

import collections
from typing import Any, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class CanineThreatHead(nn.Module):
    """
    Lightweight Behavioral Threat Head (~900 parameters).
    Classifies canine interaction feature vectors into Benign (0) or Threat (1).

    Feature Vector (8-dim):
      0: max_accel (px/frame^2)
      1: ar_var (aspect ratio variance / thrashing)
      2: overlap (1.0 if human-dog bounding boxes overlap, 0.0 otherwise)
      3: dog_area_norm (normalized dog bbox area relative to frame)
      4: person_dist_norm (normalized center distance between dog & human)
      5: dog_conf (YOLO detection confidence for dog)
      6: person_conf (YOLO detection confidence for person)
      7: motion_energy (kinematic composite kinetic metric)
    """

    def __init__(self, input_dim: int = 8, hidden_dim_1: int = 32, hidden_dim_2: int = 16, num_classes: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim_1)
        self.norm1 = nn.BatchNorm1d(hidden_dim_1)
        self.drop1 = nn.Dropout(p=0.10)
        self.fc2 = nn.Linear(hidden_dim_1, hidden_dim_2)
        self.drop2 = nn.Dropout(p=0.05)
        self.out = nn.Linear(hidden_dim_2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle 1D input during single-frame inference
        single_sample = x.ndim == 1
        if single_sample:
            x = x.unsqueeze(0)

        h = F.relu(self.fc1(x))
        if h.shape[0] > 1:
            h = self.norm1(h)
        h = self.drop1(h)

        h = F.relu(self.fc2(h))
        h = self.drop2(h)
        logits = self.out(h)

        return logits.squeeze(0) if single_sample else logits


def get_parameters(net: nn.Module) -> list[np.ndarray]:
    """Extract model parameters as a list of NumPy arrays (Flower serialization format)."""
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_parameters(net: nn.Module, parameters: list[np.ndarray]) -> None:
    """Set model parameters from a list of NumPy arrays."""
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = collections.OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def train_epoch(
    net: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Train for a single epoch. Returns (avg_loss, accuracy)."""
    net.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        outputs = net(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x_batch.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == y_batch).sum().item()
        total += x_batch.size(0)

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def evaluate_head(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evaluate model on a validation split. Returns (loss, accuracy, f1_score)."""
    net.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    tp, fp, fn = 0, 0, 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = net(x_batch)
            loss = criterion(outputs, y_batch)

            total_loss += loss.item() * x_batch.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == y_batch).sum().item()
            total += x_batch.size(0)

            tp += ((preds == 1) & (y_batch == 1)).sum().item()
            fp += ((preds == 1) & (y_batch == 0)).sum().item()
            fn += ((preds == 0) & (y_batch == 1)).sum().item()

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    precision = tp / max(tp + fp, 1e-6)
    recall = tp / max(tp + fn, 1e-6)
    f1 = 2 * (precision * recall) / max(precision + recall, 1e-6)

    return avg_loss, acc, f1
