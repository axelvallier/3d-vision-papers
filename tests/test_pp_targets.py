"""Tests for box encoding, anchors, the 2D IoU used for matching, and target assignment."""

import math

import torch

from pointpillars.anchors import make_anchors
from pointpillars.boxes import decode_boxes, direction_bin, encode_boxes, iou_2d, nearest_bev
from pointpillars.config import CAR_CONFIG, PED_CYC_CONFIG
from pointpillars.model import DetectionHead
from pointpillars.targets import assign_targets

CAR_BOX = torch.tensor([10.0, 2.0, -1.0, 3.9, 1.6, 1.5, 0.0])


def box(x=10.0, y=2.0, yaw=0.0, size=(3.9, 1.6, 1.5)):
    """A box like CAR_BOX, moved or turned."""
    return torch.tensor([x, y, -1.0, *size, yaw])


# --- boxes.py ---------------------------------------------------------------------------


def test_encode_decode_round_trip():
    """decode(encode(gt, anchor), anchor) gives gt back; a box encoded on itself is all zeros."""
    anchors = torch.stack([CAR_BOX, box(x=0.0, yaw=math.pi / 2)])
    gt = torch.tensor(
        [[11.0, 1.5, -0.8, 4.2, 1.7, 1.6, 0.3], [0.5, 2.5, -1.2, 3.5, 1.5, 1.4, 2.0]]
    )
    torch.testing.assert_close(decode_boxes(encode_boxes(gt, anchors), anchors), gt)
    torch.testing.assert_close(encode_boxes(CAR_BOX, CAR_BOX), torch.zeros(7))
    # dx is divided by the anchor's diagonal: a 1 m shift is 1 / sqrt(3.9^2 + 1.6^2).
    dx = encode_boxes(box(x=11.0), CAR_BOX)[0]
    assert math.isclose(dx.item(), 1 / math.hypot(3.9, 1.6), rel_tol=1e-5)


def test_nearest_bev_snaps_to_the_closest_axis():
    """Yaw 0 or 180 deg: length along x. Yaw 90 deg: length along y. 40 deg: like 0."""
    along_x = torch.tensor([10 - 1.95, 2 - 0.8, 10 + 1.95, 2 + 0.8])
    along_y = torch.tensor([10 - 0.8, 2 - 1.95, 10 + 0.8, 2 + 1.95])
    for yaw, expected in ((0.0, along_x), (math.pi, along_x), (math.radians(40), along_x),
                          (math.pi / 2, along_y), (-math.pi / 2, along_y)):  # fmt: skip
        torch.testing.assert_close(nearest_bev(box(yaw=yaw)), expected)


def test_iou_2d():
    """Same box: 1. Disjoint: 0. Shifted by a third of its length: (2/3) / (4/3) = 0.5."""
    a = nearest_bev(torch.stack([CAR_BOX, box(x=50.0), box(x=10 + 1.3)]))
    iou = iou_2d(a, a[:1])[:, 0]
    torch.testing.assert_close(iou, torch.tensor([1.0, 0.0, 0.5]))


def test_direction_bin():
    """0: pointing forward (cos yaw >= 0), 1: pointing backward."""
    yaws = torch.tensor([0.0, 0.3, -1.2, math.pi, 2.0, -2.5, 2 * math.pi])
    assert direction_bin(yaws).tolist() == [0, 0, 0, 1, 1, 1, 0]


# --- anchors.py -------------------------------------------------------------------------


def test_car_anchors_match_section_4_2():
    """248 x 216 cells x 2 rotations; first cell centered at (0.16, -39.52), like the official
    code's anchor offsets; size (3.9, 1.6, 1.5), z = -1; rotations 0 then 90 degrees."""
    out = make_anchors(CAR_CONFIG)
    anchors = out["anchors"]
    assert anchors.shape == (248 * 216 * 2, 7)
    torch.testing.assert_close(anchors[0], torch.tensor([0.16, -39.52, -1.0, 3.9, 1.6, 1.5, 0.0]))
    assert math.isclose(anchors[1, 6].item(), math.pi / 2, rel_tol=1e-6)
    torch.testing.assert_close(anchors[2, :2], torch.tensor([0.48, -39.52]))  # next column
    torch.testing.assert_close(out["pos_iou"].unique(), torch.tensor([0.6]))


def test_ped_cyc_anchors_order_and_thresholds():
    """Per cell: pedestrian 0 deg, pedestrian 90 deg, cyclist 0 deg, cyclist 90 deg."""
    out = make_anchors(PED_CYC_CONFIG)
    first_cell = out["anchors"][:4]
    torch.testing.assert_close(first_cell[:, 3], torch.tensor([0.8, 0.8, 1.76, 1.76]))
    torch.testing.assert_close(first_cell[0, :2], torch.tensor([0.08, -19.76]))
    torch.testing.assert_close(out["neg_iou"][:4], torch.full((4,), 0.35))


def test_anchor_i_and_prediction_i_share_a_cell():
    """Feed the head features equal to (row, col) and read them back through the box output:
    the prediction at index i comes from the cell where anchor i sits."""
    cfg = CAR_CONFIG
    head = DetectionHead(cfg)
    h, w = cfg.output_size
    features = torch.zeros(1, 6 * cfg.num_features, h, w)
    features[0, 0] = torch.arange(h)[:, None].float()  # channel 0 = row
    features[0, 1] = torch.arange(w)[None, :].float()  # channel 1 = col
    with torch.no_grad():
        head.box.weight.zero_()
        head.box.bias.zero_()
        for a in range(cfg.anchors_per_location):
            head.box.weight[a * 7 + 0, 0] = 1.0
            head.box.weight[a * 7 + 1, 1] = 1.0
        pred = head(features)["box"][0]  # (A_tot, 7)
    anchors = make_anchors(cfg)["anchors"]
    cell = cfg.pillar_size * cfg.first_stride
    row = (anchors[:, 1] - cfg.point_range[1]) / cell - 0.5
    col = (anchors[:, 0] - cfg.point_range[0]) / cell - 0.5
    torch.testing.assert_close(pred[:, 0], row, atol=1e-3, rtol=0)
    torch.testing.assert_close(pred[:, 1], col, atol=1e-3, rtol=0)


# --- targets.py -------------------------------------------------------------------------

CAR_THRESHOLDS = (torch.full((4,), 0.6), torch.full((4,), 0.45))


def test_positive_ignored_negative():
    """Car thresholds 0.6 / 0.45: IoU 1 -> positive, IoU 0.5 -> ignored, IoU 0 -> background."""
    anchors = torch.stack([CAR_BOX, box(x=11.3), box(x=50.0), box(x=50.0, yaw=math.pi / 2)])
    labels, targets = assign_targets(anchors, *CAR_THRESHOLDS, CAR_BOX[None], torch.tensor([0]))
    assert labels.tolist() == [1, -1, 0, 0]
    torch.testing.assert_close(targets, torch.zeros(4, 7))  # the positive is exactly on its box


def test_best_anchor_is_forced_positive():
    """A box whose best anchor only reaches IoU 0.3 still gets that anchor as a positive."""
    gt = box(x=12.0)  # IoU with CAR_BOX = 1.9 / 5.9 = 0.32
    anchors = torch.stack([CAR_BOX, box(x=50.0), box(x=60.0), box(x=70.0)])
    labels, targets = assign_targets(anchors, *CAR_THRESHOLDS, gt[None], torch.tensor([0]))
    assert labels.tolist() == [1, 0, 0, 0]
    torch.testing.assert_close(decode_boxes(targets[0], anchors[0]), gt)


def test_no_overlap_and_no_boxes():
    """A box touching no anchor forces nothing; a scan without boxes is all background."""
    anchors = torch.stack([CAR_BOX, box(x=20.0), box(x=30.0), box(x=40.0)])
    labels, _ = assign_targets(anchors, *CAR_THRESHOLDS, box(x=60.0)[None], torch.tensor([0]))
    assert labels.tolist() == [0, 0, 0, 0]
    labels, _ = assign_targets(anchors, *CAR_THRESHOLDS, torch.zeros(0, 7), torch.zeros(0).long())
    assert labels.tolist() == [0, 0, 0, 0]


def test_any_anchor_can_match_any_class():
    """As in the authors' code, a cyclist anchor that fits a pedestrian box becomes a positive
    for the pedestrian class (label 1 = class 0 + 1)."""
    pedestrian = box(size=(0.8, 0.6, 1.73))
    cyclist_anchor = box(size=(0.9, 0.6, 1.73))  # IoU 0.8 / 0.9 = 0.89
    far = box(x=50.0, size=(0.8, 0.6, 1.73))
    anchors = torch.stack([far, cyclist_anchor])
    labels, _ = assign_targets(
        anchors, torch.full((2,), 0.5), torch.full((2,), 0.35), pedestrian[None], torch.tensor([0])
    )
    assert labels.tolist() == [0, 1]
