"""Tests for the section 3.2 loss: focal loss, angle loss, weighting and normalization."""

import math

import torch

from pointpillars.loss import pointpillars_loss, sigmoid_focal_loss

A = 6  # anchors per scan in these tests
ANCHORS = torch.zeros(A, 7)  # yaw 0 everywhere: residual yaw = ground-truth yaw


def scan(labels, box_error=0.0, dir_right=True):
    """Predictions and targets for one scan. Positives get a box error on x and a direction
    prediction that is confidently right or wrong."""
    labels = torch.tensor(labels)
    box_targets = torch.zeros(A, 7)
    box_pred = box_targets.clone()
    box_pred[labels > 0, 0] = box_error
    dir_pred = torch.tensor([10.0, -10.0] if dir_right else [-10.0, 10.0]).expand(A, 2)
    preds = {"cls": torch.full((A, 1), -3.0), "box": box_pred, "dir": dir_pred.clone()}
    return preds, labels, box_targets


def batch(*scans):
    """Stack single-scan tuples into a batch."""
    preds = {k: torch.stack([s[0][k] for s in scans]) for k in ("cls", "box", "dir")}
    return preds, torch.stack([s[1] for s in scans]), torch.stack([s[2] for s in scans])


def test_focal_loss_values():
    """p = 0.5 on a positive: 0.25 * 0.5^2 * ln 2. A confident right answer costs ~nothing."""
    loss = sigmoid_focal_loss(torch.tensor([0.0, 10.0, -10.0]), torch.tensor([1.0, 1.0, 0.0]))
    assert math.isclose(loss[0].item(), 0.25 * 0.25 * math.log(2), rel_tol=1e-5)
    assert loss[1] < 1e-9 and loss[2] < 1e-9


def test_perfect_boxes_cost_nothing_and_a_180_degree_flip_too():
    """sin(pred - target) is 0 for an angle error of pi: that is why L_dir exists."""
    preds, labels, targets = batch(scan([1, 0, 0, 0, 0, -1]))
    assert pointpillars_loss(preds, labels, targets, ANCHORS)["loc"] == 0
    preds["box"][0, 0, 6] = math.pi
    assert pointpillars_loss(preds, labels, targets, ANCHORS)["loc"] < 1e-6


def test_ignored_anchors_do_not_count():
    """Changing the predictions of an ignored anchor (label -1) changes no part of the loss."""
    preds, labels, targets = batch(scan([1, 0, 0, 0, 0, -1], box_error=0.5))
    before = pointpillars_loss(preds, labels, targets, ANCHORS)
    preds["cls"][0, 5] = 5.0
    preds["box"][0, 5] = 3.0
    after = pointpillars_loss(preds, labels, targets, ANCHORS)
    for key in before:
        torch.testing.assert_close(after[key], before[key])


def test_each_scan_is_normalized_by_its_own_positives():
    """Same error per positive: a scan with 1 positive and one with 3 give the same loc loss,
    and the batch loss is the mean of the two scans."""
    one = scan([1, 0, 0, 0, 0, 0], box_error=0.5)
    three = scan([1, 1, 1, 0, 0, 0], box_error=0.5)
    loc_one = pointpillars_loss(*batch(one), ANCHORS)["loc"]
    loc_three = pointpillars_loss(*batch(three), ANCHORS)["loc"]
    torch.testing.assert_close(loc_one, loc_three)
    both = pointpillars_loss(*batch(one, three), ANCHORS)["total"]
    singles = [pointpillars_loss(*batch(s), ANCHORS)["total"] for s in (one, three)]
    torch.testing.assert_close(both, (singles[0] + singles[1]) / 2)
    # Smooth L1 with beta = 1/9 on an error of 0.5: 0.5 - 1/18, times beta_loc = 2.
    assert math.isclose(loc_one.item(), 2 * (0.5 - 1 / 18), rel_tol=1e-5)


def test_direction_loss():
    """Right direction: ~0. Wrong direction: about 20 (CE of a logit gap of 20) x 0.2."""
    right = pointpillars_loss(*batch(scan([1, 0, 0, 0, 0, 0])), ANCHORS)["dir"]
    wrong = pointpillars_loss(*batch(scan([1, 0, 0, 0, 0, 0], dir_right=False)), ANCHORS)["dir"]
    assert right < 1e-6
    assert math.isclose(wrong.item(), 0.2 * 20, rel_tol=1e-3)
