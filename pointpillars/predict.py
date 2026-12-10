"""Inference: network outputs -> final 3D boxes of one scan.

1. score: sigmoid of each anchor's class scores, keep the best class per anchor;
2. drop anchors scoring under 0.05, keep the 1000 best;
3. decode their residuals into boxes (section 3.2, inverse);
4. section 4.2: "axis aligned non maximum suppression with an overlap threshold of 0.5 IoU";
   keep at most 300 boxes;
5. direction (section 3.2): turn a box by 180 degrees if the direction classifier says it
   points the other way.

Steps 2 and 5 and the numbers 0.05, 1000 and 300 are not in the paper; they come from the
authors' code (voxelnet.py predict, xyres_16.proto). One difference with that code: its NMS
kernel adds 1 to every box side (a pixel convention, applied there to meters); here the IoU
is the plain one the paper describes.
"""

import math

import numpy as np
import torch

from pointpillars.boxes import decode_boxes, direction_bin, iou_2d

SCORE_THRESHOLD = 0.05
NMS_PRE_MAX = 1000
NMS_POST_MAX = 300
NMS_IOU = 0.5


def bev_envelope(boxes: torch.Tensor) -> torch.Tensor:
    """Smallest axis-aligned BEV box (x_min, y_min, x_max, y_max) around each rotated box."""
    c, s = torch.cos(boxes[:, 6]).abs(), torch.sin(boxes[:, 6]).abs()
    half_x = (boxes[:, 3] * c + boxes[:, 4] * s) / 2
    half_y = (boxes[:, 3] * s + boxes[:, 4] * c) / 2
    x, y = boxes[:, 0], boxes[:, 1]
    return torch.stack([x - half_x, y - half_y, x + half_x, y + half_y], dim=-1)


def nms(boxes: torch.Tensor, scores: torch.Tensor, threshold: float) -> torch.Tensor:
    """Greedy NMS on axis-aligned boxes (n, 4): take the best box, drop every box overlapping
    it by more than threshold, repeat. Returns kept indices, best score first."""
    order = scores.argsort(descending=True)
    iou = iou_2d(boxes[order], boxes[order]).cpu().numpy()  # (n, n), n <= 1000
    suppressed = np.zeros(len(order), dtype=bool)
    keep = []
    for i in range(len(order)):
        if suppressed[i]:
            continue
        keep.append(i)
        suppressed |= iou[i] > threshold
    return order[torch.as_tensor(keep, dtype=torch.long, device=order.device)]


@torch.no_grad()
def predict_boxes(preds: dict[str, torch.Tensor], anchors: torch.Tensor) -> list[dict]:
    """Batch outputs (cls (B, A, K), box (B, A, 7), dir (B, A, 2)) -> per scan
    {"boxes": (n, 7), "scores": (n,), "labels": (n,) 0-based class}, best score first."""
    results = []
    for cls, box, direction in zip(preds["cls"], preds["box"], preds["dir"]):
        scores, labels = torch.sigmoid(cls).max(dim=-1)  # (A,)
        candidates = torch.nonzero(scores >= SCORE_THRESHOLD).squeeze(1)
        candidates = candidates[scores[candidates].topk(min(NMS_PRE_MAX, len(candidates)))[1]]
        boxes = decode_boxes(box[candidates], anchors[candidates])
        keep = nms(bev_envelope(boxes), scores[candidates], NMS_IOU)[:NMS_POST_MAX]
        boxes = boxes[keep]
        wrong_way = direction_bin(boxes[:, 6]) != direction[candidates[keep]].argmax(dim=-1)
        boxes[:, 6] += math.pi * wrong_way.float()
        results.append(
            {
                "boxes": boxes,
                "scores": scores[candidates[keep]],
                "labels": labels[candidates[keep]],
            }
        )
    return results
