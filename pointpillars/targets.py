"""Sections 2.3 and 4.2: give every anchor a training target by matching it to the ground truth.

Section 4.2 rules: an anchor is positive if it is the best anchor for a ground-truth box or
if its IoU is above the positive threshold; negative if below the negative threshold; ignored
otherwise. Positives also get the box residuals they should predict (section 3.2).

What the paper leaves out, taken from the authors' code (second/core/target_ops.py):
- every anchor is compared with every ground-truth box, whatever their classes; an anchor's
  thresholds are those of its own class, the target class is the class of the box it matches;
- a box that overlaps no anchor at all forces no match;
- a positive anchor's target is the box it overlaps most.
"""

import torch

from pointpillars.boxes import encode_boxes, iou_2d, nearest_bev

IGNORED, BACKGROUND = -1, 0  # labels; a class k (0-based) is stored as k + 1


def assign_targets(
    anchors: torch.Tensor,
    pos_iou: torch.Tensor,
    neg_iou: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_classes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One scan: anchors (A, 7), thresholds (A,), gt_boxes (G, 7), gt_classes (G,) 0-based.

    Returns labels (A,): -1 ignored, 0 background, k + 1 for class k;
    and box_targets (A, 7): residuals for positive anchors, 0 elsewhere.
    """
    labels = torch.full((len(anchors),), IGNORED, dtype=torch.long, device=anchors.device)
    box_targets = torch.zeros_like(anchors)
    if len(gt_boxes) == 0:  # nothing to detect: every anchor is background
        labels[:] = BACKGROUND
        return labels, box_targets

    iou = iou_2d(nearest_bev(anchors), nearest_bev(gt_boxes))  # (A, G)
    anchor_best_iou, anchor_best_gt = iou.max(dim=1)  # (A,)
    gt_best_iou = iou.max(dim=0).values  # (G,)
    # Best anchor of each box (ties included). A box with no overlap at all forces nothing.
    gt_best_iou = torch.where(gt_best_iou > 0, gt_best_iou, torch.full_like(gt_best_iou, -1))
    forced = (iou == gt_best_iou[None, :]).any(dim=1)  # (A,)

    labels[anchor_best_iou < neg_iou] = BACKGROUND
    positive = forced | (anchor_best_iou >= pos_iou)  # overrides background for forced ones
    matched_gt = anchor_best_gt[positive]
    labels[positive] = gt_classes[matched_gt] + 1
    box_targets[positive] = encode_boxes(gt_boxes[matched_gt], anchors[positive])
    return labels, box_targets
