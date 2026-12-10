"""Section 3.2: L = (1 / N_pos) * (2 * L_loc + 1 * L_cls + 0.2 * L_dir).

What the paper leaves out, taken from the authors' code (second/pytorch/models/voxelnet.py
and core/losses.py):
- N_pos is counted per scan (at least 1); each scan's loss is divided by its own N_pos, then
  the scans of the batch are averaged;
- Smooth L1 uses sigma = 3, i.e. PyTorch's beta = 1 / sigma^2 = 1 / 9;
- the focal loss is a sigmoid per class; background is "0 for every class";
- L_cls counts positive and negative anchors, ignored anchors count for nothing;
  L_loc and L_dir only count positive anchors.
"""

import torch
from torch.nn import functional as F

from pointpillars.boxes import direction_bin

BETA_LOC, BETA_CLS, BETA_DIR = 2.0, 1.0, 0.2
ALPHA, GAMMA = 0.25, 2.0
SMOOTH_L1_BETA = 1 / 9  # sigma = 3 in the authors' code


def sigmoid_focal_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Elementwise focal loss [16]: -alpha_t (1 - p_t)^gamma log(p_t).

    p_t is the probability given to the right answer: p for a target 1, 1 - p for a target 0.
    alpha_t is 0.25 for targets 1 and 0.75 for targets 0. (1 - p_t)^gamma shrinks the loss of
    anchors that are already well classified, i.e. the huge mass of easy background.
    """
    p = torch.sigmoid(logits)
    p_t = targets * p + (1 - targets) * (1 - p)
    alpha_t = targets * ALPHA + (1 - targets) * (1 - ALPHA)
    cross_entropy = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return alpha_t * (1 - p_t) ** GAMMA * cross_entropy  # cross_entropy = -log(p_t)


def pointpillars_loss(
    preds: dict[str, torch.Tensor],
    labels: torch.Tensor,
    box_targets: torch.Tensor,
    anchors: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """preds from PointPillars (cls (B, A, K), box (B, A, 7), dir (B, A, 2)); labels (B, A)
    and box_targets (B, A, 7) from assign_targets; anchors (A, 7). Returns the total loss and
    its three parts (already multiplied by their beta), each averaged over the batch."""
    batch_size, _, num_classes = preds["cls"].shape
    positive = labels > 0
    negative = labels == 0
    n_pos = positive.sum(dim=1, keepdim=True).clamp(min=1).float()  # (B, 1), per scan
    pos_weight = positive.float() / n_pos  # (B, A)

    # Classification: one 0/1 target per class; background and ignored rows are all zeros.
    one_hot = F.one_hot(labels.clamp(min=0), num_classes + 1)[..., 1:].float()  # (B, A, K)
    cls_weight = (positive | negative).float() / n_pos
    cls = (sigmoid_focal_loss(preds["cls"], one_hot) * cls_weight[..., None]).sum()

    # Localization: Smooth L1 on the 7 residuals; for the angle, on sin(pred - target).
    diff = preds["box"] - box_targets
    diff = torch.cat([diff[..., :6], torch.sin(diff[..., 6:])], dim=-1)
    smooth_l1 = F.smooth_l1_loss(
        diff, torch.zeros_like(diff), beta=SMOOTH_L1_BETA, reduction="none"
    )
    loc = (smooth_l1.sum(dim=-1) * pos_weight).sum()

    # Direction: sin(pred - target) cannot tell a box from the same box turned by 180 degrees,
    # so a 2-class softmax learns which way the box points.
    gt_yaw = box_targets[..., 6] + anchors[:, 6]  # residual + anchor yaw = ground-truth yaw
    dir_ce = F.cross_entropy(preds["dir"].transpose(1, 2), direction_bin(gt_yaw), reduction="none")
    direction = (dir_ce * pos_weight).sum()

    parts = {
        "loc": BETA_LOC * loc / batch_size,
        "cls": BETA_CLS * cls / batch_size,
        "dir": BETA_DIR * direction / batch_size,
    }
    parts["total"] = parts["loc"] + parts["cls"] + parts["dir"]
    return parts
