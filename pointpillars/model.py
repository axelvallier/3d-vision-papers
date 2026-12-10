"""PointPillars network (Lang et al., 2019, Fig. 2): Pillar Feature Net, Backbone, SSD head.

Batch layout, the dense tensor of section 2.1 with a batch dimension in front:
    pillars     (B, P, N, 4)  points x, y, z, r, zero padded past num_points
    num_points  (B, P)        real points per pillar, 0 for padding pillars
    coords      (B, P, 2)     (row, col) of each pillar on the grid
"""

import torch
from torch import nn

from pointpillars.config import PillarsConfig


class PillarFeatureNet(nn.Module):
    """Section 2.1: decorate points to D = 9, Linear + BatchNorm + ReLU, max over the pillar."""

    def __init__(self, cfg: PillarsConfig):
        """One linear layer 9 -> C.

        No bias: the BatchNorm right after subtracts the mean, which cancels any bias exactly,
        and adds its own learned offset. Same function, one redundant parameter less.
        """
        super().__init__()
        self.cfg = cfg
        self.linear = nn.Linear(9, cfg.num_features, bias=False)
        self.norm = nn.BatchNorm1d(cfg.num_features)

    @staticmethod
    def point_mask(pillars: torch.Tensor, num_points: torch.Tensor) -> torch.Tensor:
        """(B, P, N) True for real points, False for padding."""
        slots = torch.arange(pillars.shape[2], device=pillars.device)
        return slots < num_points.unsqueeze(-1)

    def decorate(
        self, pillars: torch.Tensor, num_points: torch.Tensor, coords: torch.Tensor
    ) -> torch.Tensor:
        """(B, P, N, 4) -> (B, P, N, 9): x, y, z, r, x_c, y_c, z_c, x_p, y_p.

        Padding rows are set to 0 afterwards (section 2.1: zero padding).
        """
        mask = self.point_mask(pillars, num_points).unsqueeze(-1)  # (B, P, N, 1)
        xyz = pillars[..., :3]
        # c: offset to the mean of the pillar's real points.
        mean = (xyz * mask).sum(dim=2) / num_points.clamp(min=1).unsqueeze(-1)  # (B, P, 3)
        offset_mean = xyz - mean.unsqueeze(2)
        # p: offset to the pillar's x, y center. No z: a pillar has no extent in z.
        x_min, y_min = self.cfg.point_range[0], self.cfg.point_range[1]
        size = self.cfg.pillar_size
        center_x = x_min + (coords[..., 1].float() + 0.5) * size  # col -> x
        center_y = y_min + (coords[..., 0].float() + 0.5) * size  # row -> y
        center = torch.stack([center_x, center_y], dim=-1).unsqueeze(2)  # (B, P, 1, 2)
        offset_center = pillars[..., :2] - center
        features = torch.cat([pillars, offset_mean, offset_center], dim=-1)
        return features * mask

    def forward(
        self, pillars: torch.Tensor, num_points: torch.Tensor, coords: torch.Tensor
    ) -> torch.Tensor:
        """(B, P, N, 4) -> one feature vector per pillar (B, P, C)."""
        features = self.decorate(pillars, num_points, coords)  # (B, P, N, 9)
        x = self.linear(features)  # (B, P, N, C): same layer for every point
        # BatchNorm1d wants (samples, C): every point of every pillar is one sample.
        x = self.norm(x.view(-1, x.shape[-1])).view(x.shape)
        x = torch.relu(x)
        # Max over the N points of each pillar: the symmetric function of PointNet.
        return x.max(dim=2).values


def scatter_to_pseudo_image(
    features: torch.Tensor,
    coords: torch.Tensor,
    num_points: torch.Tensor,
    grid_size: tuple[int, int],
) -> torch.Tensor:
    """Section 2.1: put each pillar's (C,) vector back at its (row, col). -> (B, C, H, W).

    Padding pillars (num_points = 0) are not on the grid and are skipped.
    """
    batch_size, _, channels = features.shape
    height, width = grid_size
    canvas = features.new_zeros(channels, batch_size * height * width)
    real = num_points > 0  # (B, P)
    batch_index = torch.arange(batch_size, device=features.device).unsqueeze(1).expand_as(real)
    flat_index = batch_index * height * width + coords[..., 0] * width + coords[..., 1]  # (B, P)
    canvas[:, flat_index[real]] = features[real].t()  # empty cells stay at 0
    return canvas.view(channels, batch_size, height, width).transpose(0, 1)


def conv_block(c_in: int, c_out: int, stride: int, num_layers: int) -> nn.Sequential:
    """Section 2.2 Block(S, L, F): L 3x3 convs with F channels, each + BatchNorm + ReLU.

    The first conv is strided. Convs have no bias, for the same reason as in PillarFeatureNet.
    """
    layers = []
    for i in range(num_layers):
        layers += [
            nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, stride if i == 0 else 1, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
        ]
    return nn.Sequential(*layers)


def up_block(c_in: int, c_out: int, factor: int) -> nn.Sequential:
    """Section 2.2 Up(S_in, S_out, F): transposed conv by S_in / S_out, BatchNorm, ReLU."""
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, kernel_size=factor, stride=factor, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    )


class Backbone(nn.Module):
    """Section 3.1: Block1(S, 4, C), Block2(2S, 6, 2C), Block3(4S, 6, 4C), each upsampled to
    stride S with 2C channels, concatenated: (B, C, H, W) -> (B, 6C, H / S, W / S)."""

    def __init__(self, cfg: PillarsConfig):
        """Strides inside the top-down path are relative: S, then x2, then x2."""
        super().__init__()
        c = cfg.num_features
        self.blocks = nn.ModuleList(
            [
                conv_block(c, c, cfg.first_stride, 4),
                conv_block(c, 2 * c, 2, 6),
                conv_block(2 * c, 4 * c, 2, 6),
            ]
        )
        self.ups = nn.ModuleList(
            [up_block(c, 2 * c, 1), up_block(2 * c, 2 * c, 2), up_block(4 * c, 2 * c, 4)]
        )

    def forward(self, pseudo_image: torch.Tensor) -> torch.Tensor:
        """Top-down path keeps each block's output; each one is upsampled, then concatenated."""
        x, upsampled = pseudo_image, []
        for block, up in zip(self.blocks, self.ups):
            x = block(x)
            upsampled.append(up(x))
        return torch.cat(upsampled, dim=1)


class DetectionHead(nn.Module):
    """Section 2.3 SSD head: three 1x1 convs predicting, for each anchor of each cell,
    K class scores, 7 box residuals and 2 heading-direction scores.

    As in SSD, every anchor scores every class (K = number of classes of the network).
    Anchor order inside a cell: class of the anchor first, then rotation (see anchors.py).
    """

    def __init__(self, cfg: PillarsConfig):
        """1x1 convs from the 6C backbone features."""
        super().__init__()
        self.num_classes = len(cfg.classes)
        a = cfg.anchors_per_location
        channels = 6 * cfg.num_features
        self.cls = nn.Conv2d(channels, a * self.num_classes, 1)
        self.box = nn.Conv2d(channels, a * 7, 1)
        self.dir = nn.Conv2d(channels, a * 2, 1)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """(B, 6C, H', W') -> cls (B, A_tot, K), box (B, A_tot, 7), dir (B, A_tot, 2).

        A_tot = H' * W' * anchors_per_location, flattened in (row, col, anchor) order.
        """
        b = features.shape[0]

        def flatten(x: torch.Tensor, values_per_anchor: int) -> torch.Tensor:
            # (B, A * v, H', W') -> (B, H', W', A * v) -> (B, H' * W' * A, v)
            return x.permute(0, 2, 3, 1).reshape(b, -1, values_per_anchor)

        return {
            "cls": flatten(self.cls(features), self.num_classes),
            "box": flatten(self.box(features), 7),
            "dir": flatten(self.dir(features), 2),
        }


def init_weights(module: nn.Module) -> None:
    """Section 3.1: weights drawn from the uniform distribution of He et al. [8], biases at 0.

    He uniform: U(-b, b) with b = sqrt(6 / fan_in), which keeps the activation variance
    constant through ReLU layers. PyTorch's default init is close but not this one.
    """
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class PointPillars(nn.Module):
    """Fig. 2 end to end: dense pillar tensor of a batch -> per-anchor predictions."""

    def __init__(self, cfg: PillarsConfig):
        """Pillar Feature Net, Backbone, Detection Head, with the init of section 3.1."""
        super().__init__()
        self.cfg = cfg
        self.pfn = PillarFeatureNet(cfg)
        self.backbone = Backbone(cfg)
        self.head = DetectionHead(cfg)
        self.apply(init_weights)

    def forward(
        self, pillars: torch.Tensor, num_points: torch.Tensor, coords: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """See DetectionHead.forward for the output shapes."""
        pillar_features = self.pfn(pillars, num_points, coords)  # (B, P, C)
        pseudo_image = scatter_to_pseudo_image(
            pillar_features, coords, num_points, self.cfg.grid_size
        )  # (B, C, H, W)
        return self.head(self.backbone(pseudo_image))
