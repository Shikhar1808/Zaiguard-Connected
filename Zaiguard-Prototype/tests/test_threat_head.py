"""
tests/test_threat_head.py

The federated-learning model inside the live prototype: loading, hot-reload,
blending into dog_attack confidence, and safe fallback when absent.
"""

from __future__ import annotations

import os
import time

import pytest

torch = pytest.importorskip("torch")

from classifiers.dog_threat import DogThreatClassifier  # noqa: E402
from core.config_loader import ThresholdConfig  # noqa: E402
from federated import threat_head as th  # noqa: E402

FEATURES = [40.0, 0.05, 1.0, 0.02, 0.05, 0.9, 0.85, 42.0]


def _save_head(path, bias_threat: float) -> None:
    net = th._build_net()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.out.bias.copy_(torch.tensor([0.0, bias_threat]))
    torch.save(net.state_dict(), path)


def test_missing_model_means_rule_only(tmp_path):
    head = th.ThreatHeadModel(tmp_path / "missing.pt")
    assert not head.available
    assert head.blend(0.8, FEATURES) == (0.8, None)


def test_loads_and_blends(tmp_path):
    p = tmp_path / "head.pt"
    _save_head(p, bias_threat=10.0)            # model says ~100% threat
    head = th.ThreatHeadModel(p, weight=0.5)
    conf, prob = head.blend(0.6, FEATURES)
    assert head.available and prob > 0.99
    assert conf == pytest.approx(0.5 * 0.6 + 0.5 * prob)


def test_hot_reload_on_new_round(tmp_path, monkeypatch):
    monkeypatch.setattr(th, "_RELOAD_CHECK_S", 0.0)
    p = tmp_path / "head.pt"
    _save_head(p, bias_threat=10.0)
    head = th.ThreatHeadModel(p)
    assert head.predict_proba(FEATURES) > 0.99
    time.sleep(0.05)
    _save_head(p, bias_threat=-10.0)            # FL server exports a new round
    os.utime(p, (time.time() + 5, time.time() + 5))
    assert head.predict_proba(FEATURES) < 0.01


def test_architecture_matches_fl_project_checkpoint_keys():
    keys = set(th._build_net().state_dict().keys())
    assert keys == {"fc1.weight", "fc1.bias", "norm1.weight", "norm1.bias",
                    "norm1.running_mean", "norm1.running_var", "norm1.num_batches_tracked",
                    "fc2.weight", "fc2.bias", "out.weight", "out.bias"}


def test_load_threat_head_respects_config(tmp_path):
    class Cfg:
        extensions = {"federated": {"use_head": False}}
    assert th.load_threat_head(Cfg()) is None


def test_dog_classifier_uses_model_probability(tmp_path):
    from tests.test_dog_threat import make_packet, make_track
    p = tmp_path / "head.pt"
    _save_head(p, bias_threat=10.0)
    clf = DogThreatClassifier(ThresholdConfig(dog_attack_accel_threshold=10.0, dog_attack_min_frames=3),
                              threat_head=th.ThreatHeadModel(p, weight=0.4))
    clf.setup()
    human = make_track(track_id=2, class_label="person", bbox=[200, 200, 280, 350])
    alerts = []
    for f, box in enumerate([[50, 200, 100, 240], [80, 200, 130, 240], [150, 200, 200, 240],
                             [210, 200, 260, 240], [215, 200, 265, 240]], start=1):
        alerts += clf.classify(make_packet(frame_id=f, tracks=[make_track(1, "dog", box), human]))
    assert alerts
    assert alerts[0].extra["fl_threat_prob"] > 0.99
