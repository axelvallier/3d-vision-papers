"""Tests for the PointNet model: shapes, T-Net init, eq. (2) and permutation invariance."""

import torch

from pointnet.modeling.model import (
    PointNetCls,
    PointNetEncoder,
    TNet,
    orthogonality_loss,
    shared_mlp,
)

B, N = 4, 1024


def test_shared_mlp_is_per_point():
    """Shared MLP maps (B, 3, N) to (B, 64, N), and a point's output only depends on that point."""
    mlp = shared_mlp([3, 64]).eval()
    x = torch.randn(B, 3, N)
    out = mlp(x)
    assert out.shape == (B, 64, N)
    single = mlp(x[:, :, :1])  # feed point 0 alone
    torch.testing.assert_close(single[:, :, 0], out[:, :, 0])


def test_tnet_starts_as_identity():
    """Before training, T-Net outputs the identity matrix (B, k, k) whatever the input."""
    for k in (3, 64):
        matrices = TNet(k)(torch.randn(B, k, N))
        torch.testing.assert_close(matrices, torch.eye(k).expand(B, k, k))


def test_encoder_shapes():
    """Encoder: (B, N, 3) -> global (B, 1024), matrix (B, 64, 64), winner index (B, 1024) in [0, N)."""
    global_feature, matrix, idx = PointNetEncoder()(torch.randn(B, N, 3))
    assert global_feature.shape == (B, 1024)
    assert matrix.shape == (B, 64, 64)
    assert idx.shape == (B, 1024) and idx.min() >= 0 and idx.max() < N


def test_classifier_output_shape_and_any_number_of_points():
    """Classifier gives (B, num_classes) logits, for N = 1024 and for another N."""
    model = PointNetCls(num_classes=10).eval()
    for n in (1024, 500):
        logits, _ = model(torch.randn(B, n, 3))
        assert logits.shape == (B, 10)


def test_orthogonality_loss():
    """Eq. (2) is 0 for identity or rotation matrices and > 0 for a squashing matrix."""
    eye = torch.eye(64).expand(B, 64, 64)
    assert orthogonality_loss(eye).item() == 0
    q, _ = torch.linalg.qr(torch.randn(B, 64, 64))  # random orthogonal matrices
    assert orthogonality_loss(q).item() < 1e-6
    squash = torch.diag(torch.tensor([1.0, 0.0])).expand(B, 2, 2)  # the 2D example
    assert orthogonality_loss(squash).item() == 1.0


def test_permutation_invariance_untrained():
    """Shuffling the N points of each cloud does not change the logits, even with random weights."""
    torch.manual_seed(0)
    model = PointNetCls(num_classes=10).eval()
    # Give the T-Nets random final layers so they really transform the inputs.
    for tnet in (model.encoder.input_tnet, model.encoder.feature_tnet):
        torch.nn.init.normal_(tnet.out.weight, std=0.01)
    points = torch.randn(B, N, 3)
    shuffled = points[:, torch.randperm(N)]
    logits, _ = model(points)
    logits_shuffled, _ = model(shuffled)
    torch.testing.assert_close(logits, logits_shuffled, atol=1e-5, rtol=1e-5)
