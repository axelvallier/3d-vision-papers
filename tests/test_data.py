"""Tests for mesh parsing, surface sampling and normalization."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from pointnet.dataset import ModelNetDataset, normalize_points, read_off, sample_points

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


def _fake_cache(tmp_path, num_objects=40, num_points=1024):
    """Write a small fake .npz cache with points (M, N, 3) and labels (M,), return its path."""
    rng = np.random.default_rng(0)
    path = tmp_path / "fake_train_1024.npz"
    np.savez(
        path,
        points=rng.normal(size=(num_objects, num_points, 3)).astype(np.float32),
        labels=rng.integers(0, 10, size=num_objects).astype(np.int64),
        class_names=np.array([f"class_{i}" for i in range(10)]),
        files=np.array([f"obj_{i}.off" for i in range(num_objects)]),
    )
    return path


def test_dataset_item_shapes(tmp_path):
    """An item is a float32 cloud (N, 3) and an int64 scalar label."""
    ds = ModelNetDataset(_fake_cache(tmp_path))
    points, label = ds[0]
    assert len(ds) == 40
    assert points.shape == (1024, 3) and points.dtype == torch.float32
    assert label.shape == () and label.dtype == torch.int64


def test_dataset_without_augment_returns_cached_points(tmp_path):
    """With augment=False the cloud is exactly the cached one; with augment=True it changes."""
    path = _fake_cache(tmp_path)
    cached = torch.from_numpy(np.load(path)["points"][3])
    torch.testing.assert_close(ModelNetDataset(path)[3][0], cached)
    assert not torch.allclose(ModelNetDataset(path, augment=True)[3][0], cached)


def test_dataloader_batches(tmp_path):
    """The DataLoader stacks items into batches: points (B, N, 3), labels (B,)."""
    loader = DataLoader(ModelNetDataset(_fake_cache(tmp_path), augment=True), batch_size=32)
    points, labels = next(iter(loader))
    assert points.shape == (32, 1024, 3) and labels.shape == (32,)
