"""Tests for inference (NMS, direction) and the KITTI AP evaluation."""

import math

import numpy as np
import torch

from pointpillars.evaluate import (
    FrameResult,
    bev_and_3d_iou,
    convex_intersection_area,
    detections_in_image,
    kitti_ap,
)
from pointpillars.kitti import Calib
from pointpillars.predict import bev_envelope, nms, predict_boxes

CAR = np.array([10.0, 2.0, -1.0, 3.9, 1.6, 1.5, 0.0])


# --- predict.py -------------------------------------------------------------------------


def test_bev_envelope_of_a_turned_box():
    """A 4 x 2 box turned by 90 deg spans 2 m in x and 4 m in y."""
    env = bev_envelope(torch.tensor([[0.0, 0.0, 0.0, 4.0, 2.0, 1.0, math.pi / 2]]))
    torch.testing.assert_close(env, torch.tensor([[-1.0, -2.0, 1.0, 2.0]]), atol=1e-6, rtol=0)


def test_nms_keeps_the_best_of_overlapping_boxes():
    """Boxes 0 and 1 overlap (IoU 0.82): only the higher score survives; box 2 is apart."""
    boxes = torch.tensor([[0, 0, 4, 2], [0.2, 0, 4.2, 2], [10, 10, 14, 12]], dtype=torch.float32)
    keep = nms(boxes, torch.tensor([0.6, 0.9, 0.3]), 0.5)
    assert keep.tolist() == [1, 2]


def test_predict_boxes_flips_by_direction_and_filters_scores():
    """Two anchors on the same spot: the better one survives NMS, the low-score one is dropped
    by the 0.05 threshold; the direction classifier saying 'backward' turns the box by pi."""
    anchors = torch.tensor([[10.0, 2.0, -1.0, 3.9, 1.6, 1.5, 0.0]] * 3)
    anchors[2, 0] = 30.0
    logit = lambda p: math.log(p / (1 - p))
    preds = {
        "cls": torch.tensor([[[logit(0.9)], [logit(0.7)], [logit(0.01)]]]),
        "box": torch.zeros(1, 3, 7),
        "dir": torch.tensor([[[0.0, 5.0], [5.0, 0.0], [5.0, 0.0]]]),  # first: backward
    }
    (out,) = predict_boxes(preds, anchors)
    assert out["boxes"].shape == (1, 7)
    torch.testing.assert_close(out["scores"], torch.tensor([0.9]))
    assert math.isclose(out["boxes"][0, 6].item(), math.pi, rel_tol=1e-6)


# --- rotated IoU ------------------------------------------------------------------------


def test_convex_intersection_area():
    """Unit square vs itself shifted by 0.5: 0.5. Square vs its 45 deg turn: 2(sqrt 2 - 1)."""
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    assert math.isclose(convex_intersection_area(square, square + [0.5, 0]), 0.5)
    r = math.sqrt(0.5)
    diamond = np.array([[0.5, 0.5 - r], [0.5 + r, 0.5], [0.5, 0.5 + r], [0.5 - r, 0.5]])
    assert math.isclose(convex_intersection_area(square, diamond), 2 * (math.sqrt(2) - 1))
    assert convex_intersection_area(square, square + [5, 0]) == 0.0


def test_bev_and_3d_iou():
    """Same box: 1 and 1. Shifted by a third of its length: BEV 0.5. Raised by half its
    height: same BEV, 3D = 0.5 * (0.75 / 1.25)... computed below."""
    shifted = CAR.copy()
    shifted[0] += 3.9 / 3
    raised = CAR.copy()
    raised[2] += 0.75
    bev, iou3d = bev_and_3d_iou(np.stack([CAR, shifted, raised]), CAR[None])
    np.testing.assert_allclose(bev[:, 0], [1.0, 0.5, 1.0], atol=1e-6)
    # Raised: volume overlap is half of each box -> IoU = 0.5 / (2 - 0.5) = 1/3.
    np.testing.assert_allclose(iou3d[:, 0], [1.0, 0.5, 1 / 3], atol=1e-6)


def test_detections_in_image():
    """With the toy camera: a car ahead is kept, one far to the side is not."""
    velo_to_cam = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
    p2 = np.array([[700, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]], float)
    calib = Calib(P2=p2, R0_rect=np.eye(4), Tr_velo_to_cam=velo_to_cam)
    side = CAR.copy()
    side[1] = 60.0
    keep, height = detections_in_image(np.stack([CAR, side]), calib, (1242, 375))
    assert keep.tolist() == [True, False]
    # Car 1.5 m tall, its front at 8.05 m: about 700 * 1.5 / 8 = 130 px.
    assert 100 < height[0] < 150


# --- KITTI AP ---------------------------------------------------------------------------


def frame(gt_heights=(100.0,), detected=(True,), dt_name="Car", gt_name="Car"):
    """One frame with cars at x = 10, 20, ...; each one detected exactly or not."""
    n = len(gt_heights)
    gt = np.stack([CAR + [10 * i, 0, 0, 0, 0, 0, 0] for i in range(n)])
    found = [i for i in range(n) if detected[i]]
    return FrameResult(
        gt_names=np.array([gt_name] * n),
        gt_bbox_height=np.array(gt_heights),
        gt_occluded=np.zeros(n, int),
        gt_truncated=np.zeros(n),
        gt_boxes=gt,
        dt_names=np.array([dt_name] * len(found)),
        dt_bbox_height=np.full(len(found), 100.0),
        dt_boxes=gt[found],
        dt_scores=np.linspace(0.9, 0.5, len(found)) if found else np.zeros(0),
    )


def test_perfect_detections_give_100_and_none_give_0():
    """100 cars, all found exactly: AP 100 everywhere. Nothing found: 0."""
    perfect = kitti_ap([frame() for _ in range(100)], ["Car"])["Car"]
    assert perfect["bev"] == [100.0] * 3 and perfect["3d"] == [100.0] * 3
    missed = kitti_ap([frame(detected=(False,)) for _ in range(100)], ["Car"])["Car"]
    assert missed["3d"] == [0.0] * 3


def test_half_found_gives_six_recall_points_out_of_eleven():
    """Half the cars found, no false positive: precision 1 up to recall 0.5, so 6 of the 11
    recall points (0, 0.1, ..., 0.5) score 1: AP = 6 / 11."""
    frames = [frame(detected=(i % 2 == 0,)) for i in range(100)]
    ap = kitti_ap(frames, ["Car"])["Car"]["bev"][1]
    assert math.isclose(ap, 6 / 11 * 100, rel_tol=1e-6)


def test_small_cars_only_count_from_moderate_on():
    """Cars 30 px tall are too small for 'easy' (>= 40 px) but count for moderate and hard.
    Missing them costs nothing in easy, everything in moderate."""
    frames = [frame(gt_heights=(30.0,), detected=(False,)) for _ in range(50)]
    frames += [frame() for _ in range(50)]
    easy, moderate, _ = kitti_ap(frames, ["Car"])["Car"]["bev"]
    assert easy == 100.0
    assert moderate < 60.0


def test_a_van_is_neither_missed_nor_a_false_positive():
    """Car evaluation: an undetected Van is not a miss, a 'Car' detection on it not a FP."""
    vans = [frame(gt_name="Van") for _ in range(50)]  # each Van gets a Car detection on it
    cars = [frame() for _ in range(50)]
    assert kitti_ap(vans + cars, ["Car"])["Car"]["bev"] == [100.0] * 3


def test_overfit_report_counts_found_boxes_and_false_positives():
    """3 cars, 2 detected exactly, plus one detection on empty ground and one under the score
    threshold: found 2/3, 1 false positive."""
    from pointpillars.config import CAR_CONFIG
    from pointpillars.evaluate import overfit_report

    f = frame(gt_heights=(100.0, 100.0, 100.0), detected=(True, True, False))
    empty_ground = CAR + [0, 15, 0, 0, 0, 0, 0]
    f.dt_boxes = np.vstack([f.dt_boxes, empty_ground, CAR + [20, 0, 0, 0, 0, 0, 0]])
    f.dt_names = np.array(["Car"] * 4)
    f.dt_scores = np.array([0.9, 0.8, 0.7, 0.2])  # the last one would find car 3 but is too weak
    f.dt_bbox_height = np.full(4, 100.0)
    report = overfit_report([f], "Car", CAR_CONFIG.point_range)
    assert report.startswith("Car: found 2/3 boxes") and report.endswith("1 false positives")
