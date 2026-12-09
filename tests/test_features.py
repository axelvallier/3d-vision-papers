"""Tests for training augmentations: z rotation and Gaussian jitter."""

import math

import torch

from pointnet.features import augment, jitter, random_rotate_z, rotate_z


def test_rotate_z_quarter_turn():
    """A +90 degree turn around z sends x-axis (1,0,0) to y-axis (0,1,0) and keeps z."""
    pts = torch.tensor([[1.0, 0.0, 0.5]])  # (1, 3)
    out = rotate_z(pts, math.pi / 2)
    torch.testing.assert_close(out, torch.tensor([[0.0, 1.0, 0.5]]))


def test_random_rotation_keeps_norms_and_height():
    """Rotation around z preserves distance to origin and the z coordinate of every point (N, 3)."""
    torch.manual_seed(0)
    pts = torch.randn(1024, 3)
    out = random_rotate_z(pts)
    torch.testing.assert_close(out.norm(dim=1), pts.norm(dim=1))
    torch.testing.assert_close(out[:, 2], pts[:, 2])
    assert not torch.allclose(out, pts)  # it did rotate


def test_jitter_has_requested_std():
    """Noise added by jitter has mean ~0 and std ~0.02."""
    torch.manual_seed(0)
    pts = torch.zeros(100_000, 3)
    noise = jitter(pts) - pts
    assert abs(noise.mean().item()) < 1e-3
    assert abs(noise.std().item() - 0.02) < 5e-4


def test_augment_keeps_shape_and_dtype():
    """Full augmentation maps (N, 3) float32 to (N, 3) float32."""
    pts = torch.randn(1024, 3)
    out = augment(pts)
    assert out.shape == (1024, 3) and out.dtype == torch.float32
