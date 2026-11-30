"""
src/fl/dataset.py

Dataset loaders, live buffer reader, and multi-client partitioners for Federated Learning.
Supports:
1. Local JSONL / CSV feature datasets.
2. Local YOLO directory dataset (`images/` and `labels/`).
3. Live buffer dataset from `Zaiguard-Prototype/outputs/fl_features.jsonl`.
4. Sharding and splitting datasets across N clients (IID & non-IID).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset


class ThreatFeatureDataset(Dataset):
    """PyTorch Dataset wrapping 8-dim behavioral feature tensors and binary labels."""

    def __init__(self, features: np.ndarray | torch.Tensor, labels: np.ndarray | torch.Tensor) -> None:
        if isinstance(features, np.ndarray):
            self.features = torch.tensor(features, dtype=torch.float32)
        else:
            self.features = features.float()

        if isinstance(labels, np.ndarray):
            self.labels = torch.tensor(labels, dtype=torch.long)
        else:
            self.labels = labels.long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def load_from_jsonl(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load features and labels from a JSONL file."""
    p = Path(path)
    if not p.exists():
        return np.empty((0, 8), dtype=np.float32), np.empty((0,), dtype=np.int64)

    features = []
    labels = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                feat = data.get("features", [])
                lbl = data.get("label", 0)
                if len(feat) == 8:
                    features.append(feat)
                    labels.append(lbl)
            except Exception:
                continue

    if not features:
        return np.empty((0, 8), dtype=np.float32), np.empty((0,), dtype=np.int64)

    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int64)


def load_from_yolo_dir(dataset_dir: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse a local YOLO dataset directory and extract spatial/behavioral features.
    Computes aspect ratio, normalized area, and proximity interactions between dog and human boxes.
    """
    p = Path(dataset_dir)
    lbl_dir = p / "labels"
    if not lbl_dir.exists():
        # Try train split if exists
        lbl_dir = p / "labels" / "train" if (p / "labels" / "train").exists() else p

    label_files = list(lbl_dir.glob("*.txt"))
    features = []
    labels = []

    for lf in label_files:
        try:
            lines = lf.read_text(encoding="utf-8").strip().splitlines()
            boxes = []
            for line in lines:
                parts = line.split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    cx, cy, w, h = map(float, parts[1:5])
                    boxes.append((cls_id, cx, cy, w, h))

            dogs = [b for b in boxes if b[0] in {1, 16}]    # dog classes
            humans = [b for b in boxes if b[0] == 0]        # human class

            for _, dcx, dcy, dw, dh in dogs:
                ar = dw / max(dh, 1e-4)
                area = dw * dh
                overlap = 0.0
                min_dist = 1.0

                for _, hcx, hcy, hw, hh in humans:
                    dist = math.hypot(dcx - hcx, dcy - hcy)
                    min_dist = min(min_dist, dist)
                    # Check box overlap
                    x1_d, y1_d = dcx - dw/2, dcy - dh/2
                    x2_d, y2_d = dcx + dw/2, dcy + dh/2
                    x1_h, y1_h = hcx - hw/2, hcy - hh/2
                    x2_h, y2_h = hcx + hw/2, hcy + hh/2

                    x_overlap = max(0.0, min(x2_d, x2_h) - max(x1_d, x1_h))
                    y_overlap = max(0.0, min(y2_d, y2_h) - max(y1_d, y1_h))
                    if x_overlap > 0 and y_overlap > 0:
                        overlap = 1.0

                # Synthesize 8-dim feature vector
                # [max_accel, ar_var, overlap, dog_area, person_dist, dog_conf, person_conf, motion_energy]
                feat = [
                    8.0 if overlap else 3.0,
                    0.03 if overlap else 0.008,
                    overlap,
                    area,
                    min_dist,
                    0.85,
                    0.80 if humans else 0.0,
                    12.0 if overlap else 3.5,
                ]
                lbl = 1 if (overlap and min_dist < 0.25) else 0
                features.append(feat)
                labels.append(lbl)
        except Exception:
            continue

    if not features:
        return np.empty((0, 8), dtype=np.float32), np.empty((0,), dtype=np.int64)

    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int64)


def partition_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    client_id: int,
    num_clients: int,
    non_iid: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Partition dataset into client-specific train/val splits.
    Returns (train_x, train_y, val_x, val_y).
    """
    total = len(labels)
    if total == 0:
        return (
            np.empty((0, 8), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 8), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    rng = np.random.default_rng(seed)
    indices = np.arange(total)

    if non_iid:
        # Sort by label to create skewed non-IID shards
        order = np.argsort(labels)
        indices = indices[order]

    # Split into num_clients chunks
    client_id = max(0, min(client_id, num_clients - 1))
    chunk_size = math.ceil(total / num_clients)
    start = client_id * chunk_size
    end = min(start + chunk_size, total)

    client_idx = indices[start:end]
    rng.shuffle(client_idx)

    # 80/20 train/val split for the client
    split_pt = int(len(client_idx) * 0.8)
    train_idx = client_idx[:split_pt]
    val_idx = client_idx[split_pt:]

    return (
        features[train_idx],
        labels[train_idx],
        features[val_idx],
        labels[val_idx],
    )


def create_dataloaders(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    batch_size: int = 16,
) -> Tuple[DataLoader, DataLoader]:
    """Build PyTorch DataLoaders for client training and evaluation."""
    train_ds = ThreatFeatureDataset(train_x, train_y)
    val_ds = ThreatFeatureDataset(val_x, val_y)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    return train_loader, val_loader
