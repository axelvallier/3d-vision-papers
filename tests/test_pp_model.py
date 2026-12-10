"""Tests for the PointPillars network: decoration, invariances, scatter, output shapes."""

from dataclasses import replace

import numpy as np
import torch

from pointpillars.config import CAR_CONFIG, PED_CYC_CONFIG
from pointpillars.model import Backbone, PillarFeatureNet, PointPillars, scatter_to_pseudo_image
from pointpillars.pillars import pillarize

SMALL_CAR = replace(CAR_CONFIG, max_pillars=4)  # P = 4 keeps the dense tensors readable


def one_pillar():
    """Batch of 1 scan, P = 4: a pillar at row 1, col 2 with 3 real points, then 3 padding."""
    pillars = torch.zeros(1, 4, 100, 4)
    pillars[0, 0, :3] = torch.tensor([[0.40, -39.40, 0.0, 0.1], [0.42, -39.42, 0.3, 0.5],
                                      [0.38, -39.38, -0.3, 0.9]])  # fmt: skip
    num_points = torch.tensor([[3, 0, 0, 0]])
    coords = torch.tensor([[[1, 2], [0, 0], [0, 0], [0, 0]]])
    return pillars, num_points, coords


def test_decoration_matches_section_2_1():
    """x_c, y_c, z_c: offset to the points' mean; x_p, y_p: offset to the pillar center."""
    pillars, num_points, coords = one_pillar()
    features = PillarFeatureNet(SMALL_CAR).decorate(pillars, num_points, coords)
    assert features.shape == (1, 4, 100, 9)
    real = features[0, 0, :3]
    torch.testing.assert_close(real[:, 4:7].sum(dim=0), torch.zeros(3), atol=1e-5, rtol=0)
    # Pillar center: x = 0 + 2.5 * 0.16 = 0.40, y = -39.68 + 1.5 * 0.16 = -39.44.
    torch.testing.assert_close(real[0, 7:9], torch.tensor([0.0, 0.04]), atol=1e-5, rtol=0)
    assert not features[0, 0, 3:].any() and not features[0, 1:].any()  # zero padding


def test_pfn_ignores_padding_content_and_point_order():
    """Garbage in padding rows, or shuffling the real points, does not change the feature."""
    torch.manual_seed(0)
    pfn = PillarFeatureNet(SMALL_CAR).eval()
    pillars, num_points, coords = one_pillar()
    reference = pfn(pillars, num_points, coords)
    assert reference.shape == (1, 4, 64)

    garbage = pillars.clone()
    garbage[0, 0, 3:] = torch.randn(97, 4) * 100
    garbage[0, 1:] = torch.randn(3, 100, 4) * 100
    torch.testing.assert_close(pfn(garbage, num_points, coords), reference)

    shuffled = pillars.clone()
    shuffled[0, 0, :3] = pillars[0, 0, [2, 0, 1]]
    torch.testing.assert_close(pfn(shuffled, num_points, coords), reference)


def test_scatter_puts_features_at_their_cell():
    """Two scans, P = 2: each real vector lands at (row, col) of its scan, padding is skipped."""
    features = torch.arange(2 * 2 * 4, dtype=torch.float32).view(2, 2, 4) + 1  # (B, P, C)
    coords = torch.tensor([[[0, 0], [2, 1]], [[2, 1], [0, 0]]])
    num_points = torch.tensor([[5, 1], [3, 0]])  # scan 1's second pillar is padding
    image = scatter_to_pseudo_image(features, coords, num_points, grid_size=(3, 2))
    assert image.shape == (2, 4, 3, 2)
    torch.testing.assert_close(image[0, :, 0, 0], features[0, 0])
    torch.testing.assert_close(image[0, :, 2, 1], features[0, 1])
    torch.testing.assert_close(image[1, :, 2, 1], features[1, 0])
    assert not image[1, :, 0, 0].any()  # the padding pillar did not overwrite cell (0, 0)
    assert image.sum() == features[0].sum() + features[1, 0].sum()


def test_backbone_output_stride():
    """Output is (B, 6C, H / S, W / S): car 496x432 -> 248x216, ped/cyc 248x296 unchanged."""
    for cfg, expected in ((CAR_CONFIG, (248, 216)), (PED_CYC_CONFIG, (248, 296))):
        assert cfg.output_size == expected
        out = Backbone(cfg).eval()(torch.zeros(1, 64, *cfg.grid_size))
        assert out.shape == (1, 384, *expected)


def test_he_uniform_init():
    """Section 3.1: conv weights in [-sqrt(6 / fan_in), sqrt(6 / fan_in)], biases at 0."""
    model = PointPillars(PED_CYC_CONFIG)
    weight = model.head.cls.weight  # fan_in = 384 * 1 * 1
    bound = (6 / 384) ** 0.5
    assert weight.abs().max() <= bound and weight.abs().max() > 0.9 * bound
    assert not model.head.cls.bias.any()


def test_full_model_on_a_random_scan():
    """Random scans -> dense pillars -> model: K scores per anchor, and gradients flow."""
    cfg = replace(PED_CYC_CONFIG, max_pillars=3000)  # fewer pillars to keep the test fast
    rng = np.random.default_rng(0)
    scans = [
        rng.uniform([0, -19, -2, 0], [47, 19, 0.4, 1], (5000, 4)).astype(np.float32)
        for _ in range(2)
    ]
    pillars, num_points, coords = (
        torch.from_numpy(np.stack(x)) for x in zip(*(pillarize(s, cfg, rng) for s in scans))
    )

    model = PointPillars(cfg)
    out = model(pillars, num_points, coords)
    num_anchors = 248 * 296 * 4  # 2 classes x 2 rotations per cell
    assert out["cls"].shape == (2, num_anchors, 2)  # every anchor scores both classes
    assert out["box"].shape == (2, num_anchors, 7)
    assert out["dir"].shape == (2, num_anchors, 2)
    out["box"].sum().backward()
    assert model.pfn.linear.weight.grad.abs().sum() > 0
