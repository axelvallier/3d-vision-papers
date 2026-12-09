"""Point cloud augmentations used during training (PointNet paper, section 5.1)."""

import math

import torch


def rotate_z(points: torch.Tensor, angle: float) -> torch.Tensor:
    """Rotate a cloud (N, 3) by `angle` radians around the vertical z axis, returns (N, 3)."""
    c, s = math.cos(angle), math.sin(angle)
    rotation = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=points.dtype)
    return points @ rotation.T  # each row p becomes R p


def random_rotate_z(points: torch.Tensor) -> torch.Tensor:
    """Rotate a cloud (N, 3) by a uniform random angle in [0, 2*pi) around z, returns (N, 3)."""
    angle = 2 * math.pi * torch.rand(()).item()
    return rotate_z(points, angle)


def jitter(points: torch.Tensor, sigma: float = 0.02) -> torch.Tensor:
    """Add independent Gaussian noise N(0, sigma^2) to every coordinate of a cloud (N, 3)."""
    return points + sigma * torch.randn_like(points)


def augment(points: torch.Tensor) -> torch.Tensor:
    """Training augmentation of the paper: random z rotation then jitter, (N, 3) -> (N, 3)."""
    return jitter(random_rotate_z(points))
