"""PointNet classification network (Qi et al., 2017, Fig. 2 and supplementary C)."""

from itertools import pairwise

import torch
from torch import nn

# Layout note: PyTorch's Conv1d expects (B, C, N), channels before points. A Conv1d with
# kernel_size=1 applies the same Linear layer to each of the N points independently:
# that is exactly the paper's "shared MLP".


def shared_mlp(channels: list[int]) -> nn.Sequential:
    """Per-point MLP (1x1 Conv1d + BatchNorm + ReLU per layer), (B, C_in, N) -> (B, C_out, N)."""
    layers = []
    for c_in, c_out in pairwise(channels):  # consecutive sizes, e.g. (3, 64), (64, 64)
        layers += [nn.Conv1d(c_in, c_out, kernel_size=1), nn.BatchNorm1d(c_out), nn.ReLU()]
    return nn.Sequential(*layers)


def fc_block(c_in: int, c_out: int) -> nn.Sequential:
    """Fully connected layer + BatchNorm + ReLU on one vector per object, (B, C_in) -> (B, C_out)."""
    return nn.Sequential(nn.Linear(c_in, c_out), nn.BatchNorm1d(c_out), nn.ReLU())


class TNet(nn.Module):
    """Mini-PointNet predicting a k x k alignment matrix, (B, k, N) -> (B, k, k)."""

    def __init__(self, k: int):
        """Shared MLP (64, 128, 1024), max pool, FC (512, 256), last layer outputs k*k numbers."""
        super().__init__()
        self.k = k
        self.mlp = shared_mlp([k, 64, 128, 1024])
        self.fc = nn.Sequential(fc_block(1024, 512), fc_block(512, 256))
        self.out = nn.Linear(256, k * k)  # last layer: no BatchNorm, no ReLU
        # Start as the identity matrix: zero weights, bias = flattened identity.
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.copy_(torch.eye(k).flatten())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Look at the whole cloud x (B, k, N) and return one matrix per object (B, k, k)."""
        global_feature = self.mlp(x).max(dim=2).values  # (B, 1024)
        return self.out(self.fc(global_feature)).view(-1, self.k, self.k)


class PointNetEncoder(nn.Module):
    """Top row of Fig. 2: cloud (B, N, 3) -> global feature (B, 1024)."""

    def __init__(self):
        """Input T-Net, MLP (64, 64), feature T-Net, MLP (64, 128, 1024)."""
        super().__init__()
        self.input_tnet = TNet(3)
        self.mlp1 = shared_mlp([3, 64, 64])
        self.feature_tnet = TNet(64)
        self.mlp2 = shared_mlp([64, 64, 128, 1024])

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return global feature (B, 1024), feature matrix (B, 64, 64), argmax point index (B, 1024)."""
        # Input transform: each point (row of points) is multiplied by the 3x3 matrix.
        input_matrix = self.input_tnet(points.transpose(1, 2))  # (B, 3, 3)
        x = torch.bmm(points, input_matrix)  # (B, N, 3)
        x = self.mlp1(x.transpose(1, 2))  # (B, 64, N)
        # Feature transform: same idea on the 64 features of each point.
        feature_matrix = self.feature_tnet(x)  # (B, 64, 64)
        x = torch.bmm(x.transpose(1, 2), feature_matrix).transpose(1, 2)  # (B, 64, N)
        x = self.mlp2(x)  # (B, 1024, N)
        # Symmetric function: max over the N points, per feature. Also keep which point won.
        global_feature, winner_idx = x.max(dim=2)  # (B, 1024), (B, 1024)
        return global_feature, feature_matrix, winner_idx


class PointNetCls(nn.Module):
    """Full classification network: cloud (B, N, 3) -> class scores (B, num_classes)."""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        """Encoder, then FC (512, 256), dropout (keep ratio 0.7 in the paper), FC to num_classes."""
        super().__init__()
        self.encoder = PointNetEncoder()
        self.head = nn.Sequential(
            fc_block(1024, 512),
            fc_block(512, 256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),  # raw scores (logits), softmax is inside the loss
        )

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return logits (B, num_classes) and feature matrix (B, 64, 64) for the regularizer."""
        global_feature, feature_matrix, _ = self.encoder(points)
        return self.head(global_feature), feature_matrix


def orthogonality_loss(matrix: torch.Tensor) -> torch.Tensor:
    """Eq. (2) ||I - A A^T||_F^2 for A (B, k, k), averaged over the batch -> scalar."""
    identity = torch.eye(matrix.shape[1], device=matrix.device)
    diff = identity - torch.bmm(matrix, matrix.transpose(1, 2))  # (B, k, k)
    return (diff**2).sum(dim=(1, 2)).mean()
