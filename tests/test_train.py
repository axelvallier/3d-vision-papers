"""Tests for training utilities: val split, metrics, and a deliberate overfit."""

import csv

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pointnet.dataset import stratified_split
from pointnet.modeling.model import PointNetCls
from pointnet.modeling.predict import evaluate
from pointnet.modeling import train as train_mod
from pointnet.modeling.train import TrainConfig, train, train_one_epoch


def test_stratified_split_keeps_class_proportions():
    """15% of each class goes to val, no index is lost or duplicated."""
    labels = np.repeat(np.arange(3), [100, 40, 20])  # (160,) imbalanced classes
    train_idx, val_idx = stratified_split(labels, 0.15, seed=0)
    assert np.bincount(labels[val_idx]).tolist() == [15, 6, 3]
    assert sorted(np.concatenate([train_idx, val_idx]).tolist()) == list(range(160))


def test_evaluate_metrics_on_a_fake_model():
    """Overall vs mean class accuracy on a model that always predicts class 0."""

    class AlwaysZero(torch.nn.Module):
        """Fake classifier: (B, N, 3) -> logits (B, 2) favoring class 0."""

        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, points):
            logits = torch.tensor([[1.0, 0.0]]).expand(len(points), 2)
            return logits, None

    labels = torch.tensor([0] * 9 + [1])  # 9 objects of class 0, 1 of class 1
    loader = DataLoader(TensorDataset(torch.zeros(10, 4, 3), labels), batch_size=4)
    metrics = evaluate(AlwaysZero(), loader, num_classes=2)
    assert metrics["acc"] == 0.9  # 9/10 right overall...
    assert metrics["mean_class_acc"] == 0.5  # ...but class 1 is never found


def test_model_can_overfit_one_small_batch():
    """Sanity check: PointNet memorizes 8 random clouds with 4 labels in a few dozen steps."""
    torch.manual_seed(0)
    points, labels = torch.randn(8, 128, 3), torch.arange(8) % 4
    loader = DataLoader(TensorDataset(points, labels), batch_size=8)
    model = PointNetCls(num_classes=4, dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(100):
        stats = train_one_epoch(model, loader, optimizer, reg_weight=1e-3)
    assert stats["acc"] == 1.0  # train mode: reached after ~20 steps
    # Eval mode lags (~80 steps): BatchNorm then uses running stats, which catch up slowly.
    assert evaluate(model, loader, num_classes=4)["acc"] == 1.0


@pytest.fixture
def tiny_run(tmp_path, monkeypatch):
    """Point train() at tmp dirs, the CPU and 8 fake (64, 3) clouds instead of ModelNet."""
    monkeypatch.setattr(train_mod, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(train_mod, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(train_mod, "get_device", lambda: torch.device("cpu"))
    points, labels = torch.randn(8, 64, 3), torch.arange(8) % 2

    def fake_loaders(cfg):
        """Same contract as make_loaders: shuffled train loader with a seeded generator."""
        generator = torch.Generator().manual_seed(cfg.seed)
        data = TensorDataset(points, labels)
        train_loader = DataLoader(data, batch_size=4, shuffle=True, drop_last=True, generator=generator)
        return train_loader, DataLoader(data, batch_size=4), DataLoader(data, batch_size=4), ["a", "b"]

    monkeypatch.setattr(train_mod, "make_loaders", fake_loaders)
    return tmp_path


def read_rows(run_dir):
    """metrics.csv rows as dicts, without the wall-clock column."""
    with open(run_dir / "metrics.csv") as f:
        return [{k: v for k, v in row.items() if k != "seconds"} for row in csv.DictReader(f)]


def test_resume_matches_an_uninterrupted_run(tiny_run, monkeypatch):
    """Cut after epoch 2 then --resume: same lr schedule, metrics and weights as one 3-epoch run."""
    cfg = dict(epochs=3, lr_step=1, lr_gamma=0.5)  # lr halves every epoch: 1e-3, 5e-4, 2.5e-4
    full_dir = train(TrainConfig(run_name="full", **cfg))

    calls = []

    def crash_on_third_epoch(*args, **kwargs):
        """Behave like train_one_epoch, but simulate Ctrl+C during epoch 3."""
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return train_one_epoch(*args, **kwargs)

    monkeypatch.setattr(train_mod, "train_one_epoch", crash_on_third_epoch)
    with pytest.raises(KeyboardInterrupt):
        train(TrainConfig(run_name="cut", **cfg))
    monkeypatch.setattr(train_mod, "train_one_epoch", train_one_epoch)
    cut_dir = train(TrainConfig(), resume=tiny_run / "models" / "cut_last.pt")

    assert read_rows(cut_dir) == read_rows(full_dir)  # epochs 1-3, lr, losses, accuracies
    assert [float(r["lr"]) for r in read_rows(cut_dir)] == [1e-3, 5e-4, 2.5e-4]
    full = torch.load(tiny_run / "models" / "full_last.pt", weights_only=False)
    cut = torch.load(tiny_run / "models" / "cut_last.pt", weights_only=False)
    assert cut["epoch"] == 3
    for name, tensor in full["model_state"].items():
        assert torch.equal(tensor, cut["model_state"][name]), name
