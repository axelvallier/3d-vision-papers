"""Section 5: KITTI average precision (AP) in bird's eye view (BEV) and 3D, on the val split.

This reproduces the official KITTI evaluation as run by the authors' code (second/utils/eval.py),
in the 11-point version that was official when the paper came out:
- a detection is correct if its IoU with a ground-truth box is above 0.7 for cars, 0.5 for
  pedestrians and cyclists (BEV: rotated boxes seen from above; 3D: rotated boxes in volume);
- difficulty (section 5: "easy, moderate, and hard"): ground truth too small in the image
  (2D height), too occluded or too truncated for a level is ignored, so it neither counts as
  missed nor makes a detection a false positive. Levels are cumulative: moderate includes easy;
- a "Van" is neither a car to find nor a false positive for cars (same for "Person_sitting"
  and pedestrians); detections smaller than the level's minimum 2D height are ignored too;
- AP = mean of the interpolated precision at recall 0, 0.1, ..., 1 (11 points).

    python -m pointpillars.evaluate --checkpoint <run>/last.pt
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from pointpillars.kitti import Calib

MIN_OVERLAP = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}
NEIGHBOR_CLASS = {"Car": "Van", "Pedestrian": "Person_sitting"}
MIN_HEIGHT = (40, 25, 25)  # pixels, for easy, moderate, hard
MAX_OCCLUSION = (0, 1, 2)
MAX_TRUNCATION = (0.15, 0.3, 0.5)
NUM_SAMPLE_POINTS = 41  # recall 0, 0.025, ..., 1; the 11-point AP takes every 4th
DIFFICULTIES = ("easy", "moderate", "hard")


@dataclass
class FrameResult:
    """Ground truth and detections of one frame, as the evaluation needs them."""

    gt_names: np.ndarray  # (G,) all labels except DontCare
    gt_bbox_height: np.ndarray  # (G,) 2D box height in pixels
    gt_occluded: np.ndarray  # (G,)
    gt_truncated: np.ndarray  # (G,)
    gt_boxes: np.ndarray  # (G, 7) LiDAR boxes
    dt_names: np.ndarray  # (D,)
    dt_bbox_height: np.ndarray  # (D,) height of the detection's 2D box in the image
    dt_boxes: np.ndarray  # (D, 7)
    dt_scores: np.ndarray  # (D,)


# --- rotated IoU ------------------------------------------------------------------------


def _corners_ccw(box: np.ndarray) -> np.ndarray:
    """(4, 2) BEV corners of one box, counterclockwise."""
    c, s = np.cos(box[6]), np.sin(box[6])
    half = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * box[3:5] / 2
    return half @ np.array([[c, s], [-s, c]]) + box[:2]


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_intersection_area(p: np.ndarray, q: np.ndarray) -> float:
    """Area of the intersection of two convex counterclockwise polygons (Sutherland-Hodgman:
    cut p by each edge of q, keeping the part on the inner side)."""
    polygon = list(p)
    for i in range(len(q)):
        a, b = q[i - 1], q[i]
        clipped = []
        for j in range(len(polygon)):
            prev, cur = polygon[j - 1], polygon[j]
            prev_in, cur_in = _cross(a, b, prev) >= 0, _cross(a, b, cur) >= 0
            if prev_in != cur_in:  # the edge prev -> cur crosses the line a -> b
                d_prev, d_cur = _cross(a, b, prev), _cross(a, b, cur)
                clipped.append(prev + (cur - prev) * d_prev / (d_prev - d_cur))
            if cur_in:
                clipped.append(cur)
        polygon = clipped
        if not polygon:
            return 0.0
    xy = np.array(polygon)
    return 0.5 * abs(
        np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1))
    )


def bev_and_3d_iou(dt: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(D, 7), (G, 7) -> BEV IoU (D, G) and 3D IoU (D, G) of rotated boxes.

    3D: BEV intersection area times the overlap of the height ranges, over the union volume.
    """
    bev, iou3d = np.zeros((len(dt), len(gt))), np.zeros((len(dt), len(gt)))
    if len(dt) == 0 or len(gt) == 0:
        return bev, iou3d
    # Cheap filter first: pairs whose circumscribed circles do not meet cannot overlap.
    radius_dt = np.hypot(dt[:, 3], dt[:, 4]) / 2
    radius_gt = np.hypot(gt[:, 3], gt[:, 4]) / 2
    distance = np.linalg.norm(dt[:, None, :2] - gt[None, :, :2], axis=-1)
    corners_dt = [_corners_ccw(b) for b in dt]
    corners_gt = [_corners_ccw(b) for b in gt]
    for i, j in zip(*np.nonzero(distance < radius_dt[:, None] + radius_gt[None, :])):
        inter = convex_intersection_area(corners_dt[i], corners_gt[j])
        area_dt, area_gt = dt[i, 3] * dt[i, 4], gt[j, 3] * gt[j, 4]
        bev[i, j] = inter / (area_dt + area_gt - inter)
        top = min(dt[i, 2] + dt[i, 5] / 2, gt[j, 2] + gt[j, 5] / 2)
        bottom = max(dt[i, 2] - dt[i, 5] / 2, gt[j, 2] - gt[j, 5] / 2)
        inter_3d = inter * max(top - bottom, 0.0)
        union_3d = area_dt * dt[i, 5] + area_gt * gt[j, 5] - inter_3d
        iou3d[i, j] = inter_3d / union_3d
    return bev, iou3d


# --- detections in the image ------------------------------------------------------------


def detections_in_image(
    boxes: np.ndarray, calib: Calib, image_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Project each box's 8 corners into image 2. Returns a keep mask (D,) (the 2D box touches
    the image) and the height (D,) of the 2D box clipped to the image, as in the authors' code.
    """
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) / 2
    local = signs[None] * boxes[:, None, 3:6]  # (D, 8, 3)
    c, s = np.cos(boxes[:, 6])[:, None], np.sin(boxes[:, 6])[:, None]
    x = c * local[..., 0] - s * local[..., 1] + boxes[:, None, 0]
    y = s * local[..., 0] + c * local[..., 1] + boxes[:, None, 1]
    z = local[..., 2] + boxes[:, None, 2]
    corners = np.stack([x, y, z, np.ones_like(x)], axis=-1)  # (D, 8, 4) LiDAR, homogeneous
    pixels = corners @ calib.velo_to_rect.T @ calib.P2.T  # (D, 8, 3)
    uv = pixels[..., :2] / pixels[..., 2:3]
    left, top = uv[..., 0].min(1), uv[..., 1].min(1)
    right, bottom = uv[..., 0].max(1), uv[..., 1].max(1)
    width, height = image_size
    keep = (left <= width) & (top <= height) & (right >= 0) & (bottom >= 0)
    clipped_height = np.minimum(bottom, height) - np.maximum(top, 0)
    return keep, clipped_height


# --- the KITTI AP algorithm -------------------------------------------------------------


def clean(frame: FrameResult, name: str, level: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Per ground truth and per detection: 0 counts, 1 ignored, -1 other class.

    Returns ignored_gt (G,), ignored_dt (D,) and the number of ground truths to find.
    """
    is_class = frame.gt_names == name
    is_neighbor = frame.gt_names == NEIGHBOR_CLASS.get(name, "")
    too_hard = (
        (frame.gt_occluded > MAX_OCCLUSION[level])
        | (frame.gt_truncated > MAX_TRUNCATION[level])
        | (frame.gt_bbox_height <= MIN_HEIGHT[level])
    )
    ignored_gt = np.full(len(is_class), -1)
    ignored_gt[is_neighbor | (is_class & too_hard)] = 1
    ignored_gt[is_class & ~too_hard] = 0

    ignored_dt = np.where(frame.dt_names == name, 0, -1)
    ignored_dt[frame.dt_bbox_height < MIN_HEIGHT[level]] = 1
    return ignored_gt, ignored_dt, int((ignored_gt == 0).sum())


def match(
    overlaps: np.ndarray,
    scores: np.ndarray,
    ignored_gt: np.ndarray,
    ignored_dt: np.ndarray,
    min_overlap: float,
    threshold: float | None,
) -> tuple[int, int, int, list[float]]:
    """Official KITTI matching of one frame. Returns tp, fp, fn and the scores of the true
    positives.

    threshold=None: first pass, every detection is used and each ground truth takes the
    highest-scoring detection above min_overlap. With a threshold: detections below it are
    dropped and each ground truth takes the detection it overlaps most.
    """
    assigned = np.zeros(len(scores), dtype=bool)
    below = np.zeros(len(scores), dtype=bool) if threshold is None else scores < threshold
    tp = fn = 0
    tp_scores = []
    for g in range(len(ignored_gt)):
        if ignored_gt[g] == -1:
            continue
        best, best_value, best_is_ignored = -1, -np.inf, False
        for d in range(len(scores)):
            if ignored_dt[d] == -1 or assigned[d] or below[d] or overlaps[d, g] <= min_overlap:
                continue
            if threshold is None:
                if scores[d] > best_value:
                    best, best_value = d, scores[d]
            elif ignored_dt[d] == 0 and (overlaps[d, g] > best_value or best_is_ignored):
                best, best_value, best_is_ignored = d, overlaps[d, g], False
            elif ignored_dt[d] == 1 and best == -1:
                best, best_is_ignored = d, True  # a fallback that any real match replaces
        if best == -1:
            fn += ignored_gt[g] == 0
        elif ignored_gt[g] == 1 or ignored_dt[best] == 1:
            assigned[best] = True  # matched to something ignored: neither tp nor fp
        else:
            tp += 1
            tp_scores.append(scores[best])
            assigned[best] = True
    fp = 0
    if threshold is not None:
        fp = int((~assigned & (ignored_dt == 0) & ~below).sum())
    return tp, fp, fn, tp_scores


def recall_thresholds(tp_scores: list[float], num_gt: int) -> list[float]:
    """Score thresholds at which recall crosses 0, 1/40, 2/40, ... (official get_thresholds)."""
    scores = sorted(tp_scores, reverse=True)
    thresholds, current_recall = [], 0.0
    for i, score in enumerate(scores):
        left = (i + 1) / num_gt
        right = (i + 2) / num_gt if i < len(scores) - 1 else left
        if (right - current_recall) < (current_recall - left) and i < len(scores) - 1:
            continue
        thresholds.append(score)
        current_recall += 1 / (NUM_SAMPLE_POINTS - 1)
    return thresholds


def average_precision(
    frames: list[FrameResult], overlaps: list[np.ndarray], name: str, level: int
) -> float:
    """11-point AP (in %) of one class at one difficulty, given each frame's IoU matrix."""
    cleaned = [clean(f, name, level) for f in frames]
    num_gt = sum(c[2] for c in cleaned)
    if num_gt == 0:
        return 0.0
    min_overlap = MIN_OVERLAP[name]
    tp_scores = []
    for f, o, (ig, idt, _) in zip(frames, overlaps, cleaned):
        tp_scores += match(o, f.dt_scores, ig, idt, min_overlap, None)[3]
    thresholds = recall_thresholds(tp_scores, num_gt)
    counts = np.zeros((len(thresholds), 3))  # tp, fp, fn per threshold
    for f, o, (ig, idt, _) in zip(frames, overlaps, cleaned):
        for t, threshold in enumerate(thresholds):
            counts[t] += match(o, f.dt_scores, ig, idt, min_overlap, threshold)[:3]
    precision = np.zeros(NUM_SAMPLE_POINTS)
    if len(thresholds):
        tp, fp = counts[:, 0], counts[:, 1]
        precision[: len(thresholds)] = tp / np.maximum(tp + fp, 1)
        # Interpolation: precision at a recall = best precision at that recall or higher.
        precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(precision[::4].sum() / 11 * 100)


def kitti_ap(frames: list[FrameResult], classes: list[str]) -> dict:
    """{class: {"bev": [easy, moderate, hard], "3d": [...]}} in %."""
    pairs = [bev_and_3d_iou(f.dt_boxes, f.gt_boxes) for f in frames]
    results = {}
    for name in classes:
        results[name] = {
            metric: [
                average_precision(frames, [p[k] for p in pairs], name, level) for level in range(3)
            ]
            for k, metric in enumerate(("bev", "3d"))
        }
    return results


def overfit_report(
    frames: list[FrameResult],
    name: str,
    point_range: tuple[float, ...],
    min_iou: float = 0.7,
    min_score: float = 0.5,
) -> str:
    """Plain counts for a handful of frames, where the KITTI AP means little (it assumes
    hundreds of objects: below 40, even perfect detections score far under 100).

    Ground truth: boxes of the class centered inside the grid, any difficulty. A box is found
    if a detection with score >= min_score overlaps it with BEV IoU >= min_iou; detections
    above min_score that find nothing are false positives. Matching is greedy by score.
    """
    x_min, y_min, _, x_max, y_max, _ = point_range
    total = found = false_positives = 0
    for f in frames:
        gt_mask = (
            (f.gt_names == name)
            & (f.gt_boxes[:, 0] >= x_min) & (f.gt_boxes[:, 0] < x_max)
            & (f.gt_boxes[:, 1] >= y_min) & (f.gt_boxes[:, 1] < y_max)
        )  # fmt: skip
        gt = f.gt_boxes[gt_mask]
        dt_mask = (f.dt_names == name) & (f.dt_scores >= min_score)
        dt, scores = f.dt_boxes[dt_mask], f.dt_scores[dt_mask]
        bev, _ = bev_and_3d_iou(dt, gt)
        taken = np.zeros(len(gt), dtype=bool)
        for d in np.argsort(-scores):
            candidates = np.where(~taken & (bev[d] >= min_iou))[0]
            if len(candidates):
                taken[candidates[np.argmax(bev[d, candidates])]] = True
            else:
                false_positives += 1
        total += len(gt)
        found += int(taken.sum())
    return (
        f"{name}: found {found}/{total} boxes (BEV IoU >= {min_iou}, score >= {min_score}), "
        f"{false_positives} false positives"
    )


def format_ap(results: dict) -> str:
    """Table like the paper's: one line per class and metric, easy / moderate / hard."""
    lines = [f"{'':12}{'metric':>8}" + "".join(f"{d:>10}" for d in DIFFICULTIES)]
    for name, metrics in results.items():
        for metric, values in metrics.items():
            lines.append(f"{name:12}{metric:>8}" + "".join(f"{v:10.2f}" for v in values))
    return "\n".join(lines)


if __name__ == "__main__":
    from pointpillars.train import evaluate_checkpoint

    parser = argparse.ArgumentParser(description="KITTI val AP of a PointPillars checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    results = evaluate_checkpoint(args.checkpoint)
    print(format_ap(results))
    (args.checkpoint.parent / "val_ap.json").write_text(json.dumps(results, indent=2))
