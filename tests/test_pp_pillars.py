"""Tests for grouping a scan into pillars: grid position, caps P and N, cropping."""

from dataclasses import replace

import numpy as np

from pointpillars.config import CAR_CONFIG
from pointpillars.pillars import pillarize

# Small grid for readable tests: x in [0, 1.6), y in [-0.8, 0.8): 10 x 10 cells of 0.16 m.
CFG = replace(CAR_CONFIG, point_range=(0.0, -0.8, -3.0, 1.6, 0.8, 1.0), max_pillars=50)


def test_points_land_in_the_right_pillar():
    """A point at x = 0.5, y = 0.1 is in column floor(0.5 / 0.16) = 3, row floor(0.9 / 0.16) = 5."""
    points = np.array([[0.5, 0.1, 0.0, 0.7], [0.52, 0.12, -0.5, 0.2]], dtype=np.float32)
    pillars, num_points, coords = pillarize(points, CFG, np.random.default_rng(0))
    assert pillars.shape == (CFG.max_pillars, CFG.max_points, 4)  # always the dense (P, N, 4)
    assert num_points.tolist() == [2] + [0] * (CFG.max_pillars - 1)  # the rest is padding
    np.testing.assert_array_equal(coords[0], [5, 3])
    # Both points are there (in shuffled order), the rest is zero padding.
    np.testing.assert_allclose(np.sort(pillars[0, :2, 3]), [0.2, 0.7])
    assert not pillars[0, 2:].any()


def test_out_of_range_points_are_dropped():
    """Points outside x, y or z range give no pillar: only padding comes out."""
    points = np.array([[-0.1, 0, 0, 0], [0.5, 0.9, 0, 0], [0.5, 0, 1.5, 0]], dtype=np.float32)
    pillars, num_points, _ = pillarize(points, CFG, np.random.default_rng(0))
    assert not num_points.any() and not pillars.any()


def test_caps_on_points_and_pillars():
    """200 points in one cell are cut to N = 100; 100 occupied cells are cut to P = 50."""
    rng = np.random.default_rng(0)
    crowded = np.tile([[0.05, -0.75, 0.0, 0.0]], (200, 1))
    pillars, num_points, _ = pillarize(crowded.astype(np.float32), CFG, rng)
    assert num_points[0] == 100 and num_points[1:].sum() == 0

    cols, rows = np.meshgrid(np.arange(10), np.arange(10))
    centers = np.column_stack([cols.ravel() * 0.16 + 0.08, rows.ravel() * 0.16 - 0.72])
    everywhere = np.column_stack([centers, np.zeros((100, 2))]).astype(np.float32)
    pillars, num_points, coords = pillarize(everywhere, CFG, rng)
    assert len(pillars) == CFG.max_pillars and (num_points == 1).all()  # all 50 slots real
    assert len(np.unique(coords[:, 0] * 10 + coords[:, 1])) == CFG.max_pillars  # no duplicates


def test_every_kept_point_comes_from_the_scan_and_its_cell():
    """On a random scan, each real point of a pillar falls in that pillar's cell."""
    rng = np.random.default_rng(1)
    points = rng.uniform([0, -0.8, -3, 0], [1.6, 0.8, 1, 1], size=(2000, 4)).astype(np.float32)
    pillars, num_points, coords = pillarize(points, replace(CFG, max_pillars=12000), rng)
    assert num_points.sum() == 2000  # 100 cells, ~20 points each: nothing capped
    for p in np.flatnonzero(num_points):
        real = pillars[p, : num_points[p]]
        np.testing.assert_array_equal(((real[:, 0] - 0.0) / 0.16).astype(int), coords[p, 1])
        np.testing.assert_array_equal(((real[:, 1] + 0.8) / 0.16).astype(int), coords[p, 0])
