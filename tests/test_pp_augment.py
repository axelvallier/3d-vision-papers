"""Tests for the section 4.3 augmentation and its geometry helpers."""

import numpy as np

from pointpillars.augment import (
    boxes_collide,
    global_augment,
    noise_per_object,
    points_in_boxes,
    sample_ground_truth,
)


def box(x, y, yaw=0.0, size=(3.9, 1.6, 1.5), z=-1.0):
    """A (7,) box."""
    return np.array([x, y, z, *size, yaw], dtype=np.float32)


def points_inside(b, n, rng):
    """n random points (n, 4) inside box b."""
    local = rng.uniform(-0.45, 0.45, (n, 3)) * b[3:6]
    c, s = np.cos(b[6]), np.sin(b[6])
    xy = np.stack([c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1]], -1)
    xyz = np.column_stack([xy + b[:2], local[:, 2] + b[2]])
    return np.column_stack([xyz, rng.uniform(0, 1, n)]).astype(np.float32)


def test_points_in_rotated_box():
    """A 4 x 1 box turned by 90 deg spans y, not x."""
    b = box(0, 0, yaw=np.pi / 2, size=(4, 1, 2), z=0)
    pts = np.array([[0, 1.5, 0], [1.5, 0, 0], [0, 0, 0.9], [0, 0, 1.1]], dtype=np.float32)
    assert points_in_boxes(pts, b[None])[:, 0].tolist() == [True, False, True, False]


def test_collision_uses_the_rotated_shapes():
    """Two 1 x 1 squares turned by 45 deg, offset by (1.2, 1.2): their axis-aligned envelopes
    overlap, the real squares do not."""
    a = box(0, 0, yaw=np.pi / 4, size=(1, 1, 1))
    b = box(1.2, 1.2, yaw=np.pi / 4, size=(1, 1, 1))
    assert not boxes_collide(a[None], b[None])[0, 0]
    assert boxes_collide(a[None], box(0.5, 0.0)[None])[0, 0]
    assert boxes_collide(a[None], np.zeros((0, 7))).shape == (1, 0)


def test_global_augmentation_moves_points_with_boxes():
    """After flip, rotation, scaling and translation, every point is still in its box."""
    rng = np.random.default_rng(0)
    boxes = np.stack([box(10, 2, 0.3), box(20, -4, 2.0)])
    points = np.vstack([points_inside(b, 50, rng) for b in boxes])
    for seed in range(10):
        new_points, new_boxes = global_augment(points, boxes, np.random.default_rng(seed))
        inside = points_in_boxes(new_points, new_boxes)
        assert inside[:50, 0].all() and inside[50:, 1].all()
        assert 0.95 * 3.9 <= new_boxes[0, 3] <= 1.05 * 3.9  # sizes scale with the scan


def test_noise_per_object_keeps_points_in_their_box_and_avoids_collisions():
    """A moved object carries its points; a fixed one does not move; nothing overlaps."""
    rng = np.random.default_rng(0)
    boxes = np.stack([box(10, 0), box(10, 2.0), box(30, 0)])  # first two are 0.4 m apart
    points = np.vstack([points_inside(b, 30, rng) for b in boxes])
    movable = np.array([True, True, False])
    new_points, new_boxes = noise_per_object(points, boxes, movable, rng)
    np.testing.assert_array_equal(new_boxes[2], boxes[2])
    assert not np.array_equal(new_boxes[0], boxes[0])
    inside = points_in_boxes(new_points, new_boxes)
    for k in range(3):
        assert inside[30 * k : 30 * (k + 1), k].all()
    collisions = boxes_collide(new_boxes, new_boxes)
    assert not collisions[~np.eye(3, dtype=bool)].any()


def test_sampling_pastes_only_free_objects_and_clears_their_place():
    """Of two database cars, the one overlapping the scan's car is dropped; the other is pasted
    with its points, and scan points that were where it lands are removed."""
    rng = np.random.default_rng(0)
    scene_box = box(10, 0)
    free_box = box(25, 5)
    scene_points = np.vstack(
        [points_inside(scene_box, 40, rng), points_inside(free_box, 7, rng)]  # 7 "old" points
    )
    database = {
        "Car": [
            {"box": box(10.5, 0.3), "points": points_inside(box(0, 0, z=0), 20, rng)},
            {"box": free_box, "points": points_inside(box(0, 0, z=0), 30, rng)},
        ]
    }
    points, boxes, names = sample_ground_truth(
        scene_points, scene_box[None], np.array(["Car"]), database, ["Car"], rng
    )
    assert names.tolist() == ["Car", "Car"]
    np.testing.assert_array_equal(boxes[1], free_box)
    inside_new = points_in_boxes(points, boxes[1:])[:, 0]
    assert inside_new.sum() == 30  # the 30 pasted points, the 7 old ones are gone
    assert len(points) == 40 + 30
