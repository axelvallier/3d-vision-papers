"""Tests for mesh parsing, surface sampling and normalization."""

import numpy as np

from pointnet.dataset import normalize_points, read_off, sample_points

# Right triangle with corners (0,0,0), (1,0,0), (0,1,0): area 0.5, lies in the z=0 plane.
UNIT_TRIANGLE_V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
UNIT_TRIANGLE_F = np.array([[0, 1, 2]])


def test_read_off_handles_both_header_styles(tmp_path):
    """Standard and malformed ('OFF3 1 0') headers give vertices (3, 3) and faces (1, 3)."""
    body = "3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
    for i, text in enumerate(["OFF\n" + body, "OFF" + body]):
        path = tmp_path / f"mesh_{i}.off"
        path.write_text(text)
        vertices, faces = read_off(path)
        assert vertices.shape == (3, 3) and faces.shape == (1, 3)
        np.testing.assert_array_equal(faces, [[0, 1, 2]])


def test_samples_stay_inside_triangle():
    """Every sampled point (N, 3) lies inside the triangle."""
    rng = np.random.default_rng(0)
    pts = sample_points(UNIT_TRIANGLE_V, UNIT_TRIANGLE_F, 10_000, rng)
    assert pts.shape == (10_000, 3)
    assert np.all(pts[:, 2] == 0)
    assert np.all(pts[:, :2] >= 0) and np.all(pts[:, :2].sum(axis=1) <= 1 + 1e-6)


def test_samples_are_uniform_inside_triangle():
    """The corner sub-triangle x+y < 1/sqrt(2) covers half the area, so it gets ~half the points."""
    rng = np.random.default_rng(0)
    pts = sample_points(UNIT_TRIANGLE_V, UNIT_TRIANGLE_F, 100_000, rng)
    fraction = np.mean(pts[:, 0] + pts[:, 1] < 1 / np.sqrt(2))
    assert abs(fraction - 0.5) < 0.01


def test_triangles_are_picked_proportionally_to_area():
    """A triangle 3x larger than another receives ~3/4 of the points."""
    small = UNIT_TRIANGLE_V
    big = UNIT_TRIANGLE_V * np.sqrt(3) + np.array([10, 0, 0], dtype=np.float32)  # area x3
    vertices = np.concatenate([small, big])  # (6, 3)
    faces = np.array([[0, 1, 2], [3, 4, 5]])  # (2, 3)
    pts = sample_points(vertices, faces, 100_000, np.random.default_rng(0))
    assert abs(np.mean(pts[:, 0] >= 10) - 0.75) < 0.01


def test_normalize_points_fits_unit_sphere():
    """Normalized cloud (N, 3) has zero centroid and max distance to origin equal to 1."""
    pts = np.random.default_rng(0).normal(loc=5.0, scale=20.0, size=(1024, 3))
    out = normalize_points(pts)
    np.testing.assert_allclose(out.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1).max(), 1.0)
