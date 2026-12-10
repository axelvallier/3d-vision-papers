"""Box tools: residual encoding (section 3.2), 2D IoU for matching (sections 2.3, 4.2),
heading direction bin (section 3.2).

Boxes are (x, y, z, l, w, h, yaw) in the LiDAR frame, z at the box center (see config.py).
"""

import math

import torch


def encode_boxes(gt: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Section 3.2 residuals of gt boxes w.r.t. their anchors, (..., 7) -> (..., 7).

    dx = (x_gt - x_a) / d_a with d_a = sqrt(w_a^2 + l_a^2) the anchor's BEV diagonal (same for
    dy), dz = (z_gt - z_a) / h_a, dl = log(l_gt / l_a) (same for w, h), dyaw = yaw_gt - yaw_a.

    The paper writes the angle residual as sin(yaw_gt - yaw_a). The authors' code stores the
    raw difference here and applies the sine inside the loss (loss.py), which is the same thing.
    """
    xa, ya, za, la, wa, ha, ra = anchors.unbind(-1)
    xg, yg, zg, lg, wg, hg, rg = gt.unbind(-1)
    diagonal = torch.sqrt(la**2 + wa**2)
    return torch.stack(
        [
            (xg - xa) / diagonal,
            (yg - ya) / diagonal,
            (zg - za) / ha,
            torch.log(lg / la),
            torch.log(wg / wa),
            torch.log(hg / ha),
            rg - ra,
        ],
        dim=-1,
    )


def decode_boxes(residuals: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Inverse of encode_boxes: network residuals + anchors -> boxes (..., 7)."""
    xa, ya, za, la, wa, ha, ra = anchors.unbind(-1)
    dx, dy, dz, dl, dw, dh, dr = residuals.unbind(-1)
    diagonal = torch.sqrt(la**2 + wa**2)
    return torch.stack(
        [
            dx * diagonal + xa,
            dy * diagonal + ya,
            dz * ha + za,
            torch.exp(dl) * la,
            torch.exp(dw) * wa,
            torch.exp(dh) * ha,
            dr + ra,
        ],
        dim=-1,
    )


def nearest_bev(boxes: torch.Tensor) -> torch.Tensor:
    """Rotated boxes (..., 7) -> axis-aligned BEV boxes (..., 4) as (x_min, y_min, x_max, y_max).

    The paper matches with "2D IoU [4]" (ref [4] = PASCAL VOC, axis-aligned boxes). The authors'
    code (nearest_iou_similarity) snaps each box to the nearest axis: if its yaw is closer to
    90 degrees than to 0 (modulo 180), length and width swap; the rotation is then dropped.
    """
    x, y, length, width, yaw = (
        boxes[..., 0],
        boxes[..., 1],
        boxes[..., 3],
        boxes[..., 4],
        boxes[..., 6],
    )
    yaw_mod_pi = yaw - torch.floor(yaw / math.pi + 0.5) * math.pi  # in [-pi/2, pi/2)
    swap = yaw_mod_pi.abs() > math.pi / 4
    extent_x = torch.where(swap, width, length)
    extent_y = torch.where(swap, length, width)
    return torch.stack(
        [x - extent_x / 2, y - extent_y / 2, x + extent_x / 2, y + extent_y / 2], -1
    )


def iou_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU of every axis-aligned box of a (A, 4) with every box of b (G, 4) -> (A, G)."""
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(dim=-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(dim=-1)
    return intersection / (area_a[:, None] + area_b[None, :] - intersection)


def direction_bin(yaw: torch.Tensor) -> torch.Tensor:
    """Section 3.2 heading class: 1 if the box points backward (cos yaw < 0), else 0.

    The paper delegates to SECOND [28]: the class is the sign of the yaw in SECOND's angle
    convention (KITTI's camera rotation_y). In our LiDAR convention that sign is the sign of
    -cos(yaw), since rotation_y = -yaw - pi/2. The boundary is a box pointing sideways (along y),
    far from where most cars point (along the road, x).
    """
    return (torch.cos(yaw) < 0).long()
