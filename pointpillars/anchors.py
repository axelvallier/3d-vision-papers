"""Section 4.2: one anchor per class and per rotation (0 and 90 degrees) at every cell of the
backbone output grid.

Order of the flattened anchors: row, then column, then class, then rotation. It matches the
order in which DetectionHead flattens its predictions, so anchor i and prediction i belong
together.
"""

import torch

from pointpillars.config import PillarsConfig


def make_anchors(cfg: PillarsConfig) -> dict[str, torch.Tensor]:
    """Return anchors (A_tot, 7) and the matching thresholds of each anchor (A_tot,).

    Anchors sit at the center of each output cell; one output cell spans S pillars, so
    S * 0.16 m. Thresholds come from the class of the anchor (section 4.2).
    """
    height, width = cfg.output_size
    cell = cfg.pillar_size * cfg.first_stride
    x_min, y_min = cfg.point_range[0], cfg.point_range[1]
    ys = y_min + (torch.arange(height) + 0.5) * cell  # (H',)
    xs = x_min + (torch.arange(width) + 0.5) * cell  # (W',)

    per_cell = []  # the anchors_per_location boxes of one cell, without x, y
    pos_iou, neg_iou = [], []
    for spec in cfg.classes:
        for yaw in cfg.anchor_rotations:
            per_cell.append([spec.z_center, *spec.size, yaw])
            pos_iou.append(spec.pos_iou)
            neg_iou.append(spec.neg_iou)
    per_cell = torch.tensor(per_cell)  # (A, 5): z, l, w, h, yaw
    a = len(per_cell)

    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H', W') each
    xy = torch.stack([grid_x, grid_y], dim=-1)  # (H', W', 2)
    anchors = torch.cat(
        [
            xy[:, :, None, :].expand(height, width, a, 2),
            per_cell[None, None].expand(height, width, a, 5),
        ],
        dim=-1,
    )  # (H', W', A, 7)
    repeat = height * width
    return {
        "anchors": anchors.reshape(-1, 7),
        "pos_iou": torch.tensor(pos_iou).repeat(repeat),
        "neg_iou": torch.tensor(neg_iou).repeat(repeat),
    }
