"""
tests/test_fl.py

Unit and integration tests for ZaiGuard Federated Learning modules:
- Model forward/backward pass
- Flower parameter serialization / deserialization
- Dataset loading & partitioning
- Mimic Engine non-IID synthesis
- Local training and metric evaluation
"""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

# Add FL-Project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.fl.dataset import ThreatFeatureDataset, create_dataloaders, partition_dataset
from src.fl.mimic import EdgeMimicEngine
from src.fl.models import CanineThreatHead, evaluate_head, get_parameters, set_parameters, train_epoch


def test_canine_threat_head_forward():
    net = CanineThreatHead()

    # Batch test
    batch_input = torch.randn(4, 8)
    out = net(batch_input)
    assert out.shape == (4, 2), f"Expected shape (4, 2), got {out.shape}"

    # Single sample test (1D)
    single_input = torch.randn(8)
    out_single = net(single_input)
    assert out_single.shape == (2,), f"Expected shape (2,), got {out_single.shape}"


def test_parameter_serialization_roundtrip():
    net1 = CanineThreatHead()
    params = get_parameters(net1)
    assert isinstance(params, list)
    assert len(params) > 0

    net2 = CanineThreatHead()
    set_parameters(net2, params)

    params2 = get_parameters(net2)
    for p1, p2 in zip(params, params2):
        np.testing.assert_allclose(p1, p2, atol=1e-6)


def test_mimic_engine_feature_generation():
    engine_node1 = EdgeMimicEngine(client_id="laptop-01", num_samples=100)
    feat1, lbl1 = engine_node1.generate_features()

    assert feat1.shape == (100, 8), f"Expected (100, 8), got {feat1.shape}"
    assert lbl1.shape == (100,), f"Expected (100,), got {lbl1.shape}"
    assert set(np.unique(lbl1)).issubset({0, 1})

    # Test non-IID behavior between different nodes
    engine_node2 = EdgeMimicEngine(client_id="laptop-02", num_samples=100)
    feat2, lbl2 = engine_node2.generate_features()

    # Assert different random distributions across clients
    assert not np.array_equal(feat1, feat2)


def test_dataset_partitioning():
    engine = EdgeMimicEngine(client_id="laptop-01", num_samples=100)
    feat, lbl = engine.generate_features()

    train_x, train_y, val_x, val_y = partition_dataset(
        features=feat,
        labels=lbl,
        client_id=0,
        num_clients=2,
        non_iid=True,
    )

    assert len(train_x) == len(train_y)
    assert len(val_x) == len(val_y)
    assert len(train_x) + len(val_x) == 50  # half of 100 samples


def test_local_training_and_evaluation():
    engine = EdgeMimicEngine(client_id="laptop-01", num_samples=120)
    feat, lbl = engine.generate_features()

    train_x, train_y, val_x, val_y = partition_dataset(feat, lbl, 0, 2)
    train_loader, val_loader = create_dataloaders(train_x, train_y, val_x, val_y, batch_size=16)

    net = CanineThreatHead()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # Initial loss
    loss_0, acc_0, _ = evaluate_head(net, val_loader, criterion, torch.device("cpu"))

    # Train 3 epochs
    for _ in range(3):
        train_epoch(net, train_loader, optimizer, criterion, torch.device("cpu"))

    # Post-training evaluation
    loss_1, acc_1, f1 = evaluate_head(net, val_loader, criterion, torch.device("cpu"))

    assert 0.0 <= acc_1 <= 1.0
    assert 0.0 <= f1 <= 1.0


def test_default_export_path_points_at_the_prototype(tmp_path):
    """Checks the path (creating models/fl/ if missing); no model is trained or saved."""
    from src.fl.fl_server import SaveModelStrategy
    strategy = SaveModelStrategy(checkpoint_dir=str(tmp_path))
    repo_root = Path(__file__).resolve().parents[2]
    assert strategy.prototype_export == repo_root / "Zaiguard-Prototype/models/fl/canine_threat_head.pt"
