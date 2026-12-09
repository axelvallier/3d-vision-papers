"""Tests for training utilities: val split, metrics, and a deliberate overfit."""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from pointnet.dataset import stratified_split
from pointnet.modeling.model import PointNetCls
from pointnet.modeling.predict import evaluate
from pointnet.modeling.train import train_one_epoch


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
