"""Section 4.3 data augmentation, in the paper's order:

1. ground-truth sampling: paste objects cut out of other scans (15 cars, 0 pedestrians,
   8 cyclists) into the current scan;
2. per-object noise: each ground-truth box is rotated by U(-pi/20, pi/20) and translated by
   N(0, 0.25) on x, y, z, together with its points;
3. global: random mirror flip along the x axis, then global rotation and scaling, then a global
   translation N(0, 0.2) on x, y, z, applied to the whole scan and all boxes.

What the paper leaves out, taken from SECOND [28] and the authors' code (xyres_16.proto):
- a pasted or moved object must not collide (overlap in bird's eye view) with another box;
  colliding pastes are dropped, a moved object keeps its place after 100 failed tries;
- scan points inside a pasted box are removed, so the pasted object is not mixed with them;
- only database objects with >= 5 points and a KITTI difficulty level are pasted;
- the N(0, s) of the paper are standard deviations; global rotation is U(-pi/4, pi/4) and
  global scaling U(0.95, 1.05) (the paper only cites [31, 28] for them).

Everything here is numpy on one scan, in the data loader. Boxes are (x, y, z, l, w, h, yaw).
"""

import numpy as np

SAMPLES_PER_CLASS = {"Car": 15, "Pedestrian": 0, "Cyclist": 8}
MIN_POINTS_TO_SAMPLE = 5
OBJECT_ROTATION = np.pi / 20  # half-width of the uniform noise
OBJECT_TRANSLATION_STD = 0.25
OBJECT_NOISE_TRIES = 100
GLOBAL_ROTATION = np.pi / 4
GLOBAL_SCALING = (0.95, 1.05)
GLOBAL_TRANSLATION_STD = 0.2


# --- geometry ---------------------------------------------------------------------------


def rotate_z(xy: np.ndarray, angle: float | np.ndarray) -> np.ndarray:
    """Rotate (..., 2) points counterclockwise by angle around the origin."""
    c, s = np.cos(angle), np.sin(angle)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


def bev_corners(boxes: np.ndarray) -> np.ndarray:
    """(K, 7) -> (K, 4, 2) corners of each box seen from above."""
    half = boxes[:, None, 3:5] / 2 * np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])  # (K, 4, 2)
    return rotate_z(half, boxes[:, None, 6]) + boxes[:, None, :2]


def boxes_collide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(K, 7), (M, 7) -> (K, M) True where the two boxes overlap in bird's eye view.

    Separating axis test: two rectangles are apart if and only if, along one of their 4 edge
    directions, their shadows do not overlap.
    """
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=bool)

    def edge_axes(boxes):  # (n, 2, 2): the box's length and width directions
        c, s = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
        return np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], axis=1)

    k, m = len(a), len(b)
    axes = np.concatenate(
        [
            np.broadcast_to(edge_axes(a)[:, None], (k, m, 2, 2)),
            np.broadcast_to(edge_axes(b)[None], (k, m, 2, 2)),
        ],
        axis=2,
    )  # (K, M, 4, 2)
    shadow_a = np.einsum("kmad,kcd->kmac", axes, bev_corners(a))  # (K, M, 4 axes, 4 corners)
    shadow_b = np.einsum("kmad,mcd->kmac", axes, bev_corners(b))
    apart = (shadow_a.max(-1) < shadow_b.min(-1)) | (shadow_b.max(-1) < shadow_a.min(-1))
    return ~apart.any(axis=-1)


def points_in_boxes(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(M, >=3), (K, 7) -> (M, K) True where point m is inside box k.

    For speed, the exact test (in the box's own frame) only runs on the points of a square
    around the box that contains it whatever its rotation (half side = half diagonal).
    """
    inside = np.zeros((len(points), len(boxes)), dtype=bool)
    for k, box in enumerate(boxes):
        reach = np.hypot(box[3], box[4]) / 2
        near = np.flatnonzero(
            (np.abs(points[:, 0] - box[0]) <= reach) & (np.abs(points[:, 1] - box[1]) <= reach)
        )
        offset = points[near, :3] - box[:3]
        local_xy = rotate_z(offset[:, :2], -box[6])  # in the box's own frame
        inside[near, k] = (
            (np.abs(local_xy[:, 0]) <= box[3] / 2)
            & (np.abs(local_xy[:, 1]) <= box[4] / 2)
            & (np.abs(offset[:, 2]) <= box[5] / 2)
        )
    return inside


# --- 1. ground-truth sampling -----------------------------------------------------------


def sample_ground_truth(
    points: np.ndarray,
    boxes: np.ndarray,
    names: np.ndarray,
    database: dict[str, list[dict]],
    classes: list[str],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paste database objects of the network's classes into the scan.

    database[name] is a list of {"box": (7,), "points": (n, 4) relative to the box center}.
    Pasted objects keep the place they had in their own scan; the ones colliding with a box
    already there (any class) or with an earlier paste are dropped.
    """
    occupied = boxes
    new_boxes, new_points, new_names = [], [], []
    for name in classes:
        pool = database.get(name, [])
        count = min(SAMPLES_PER_CLASS[name], len(pool))
        for index in rng.choice(len(pool), count, replace=False):
            obj = pool[index]
            if boxes_collide(obj["box"][None], occupied).any():
                continue
            occupied = np.vstack([occupied, obj["box"][None]])
            new_boxes.append(obj["box"])
            new_points.append(obj["points"] + np.r_[obj["box"][:3], 0])
            new_names.append(name)
    if not new_boxes:
        return points, boxes, names
    new_boxes = np.stack(new_boxes)
    points = points[~points_in_boxes(points, new_boxes).any(axis=1)]
    return (
        np.vstack([points, *new_points]).astype(np.float32),
        np.vstack([boxes, new_boxes]).astype(np.float32),
        np.concatenate([names, new_names]),
    )


# --- 2. per-object noise ----------------------------------------------------------------


def noise_per_object(
    points: np.ndarray, boxes: np.ndarray, movable: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate each movable box (and its points) around its own center, then translate it.

    A draw is kept only if the moved box collides with no other box; after 100 failed draws
    the object stays where it is.
    """
    points, boxes = points.copy(), boxes.copy()
    inside = points_in_boxes(points, boxes)  # (M, K), computed before anything moves
    for k in np.flatnonzero(movable):
        others = np.delete(boxes, k, axis=0)
        for _ in range(OBJECT_NOISE_TRIES):
            angle = rng.uniform(-OBJECT_ROTATION, OBJECT_ROTATION)
            shift = rng.normal(0.0, OBJECT_TRANSLATION_STD, size=3)
            moved = boxes[k].copy()
            moved[:3] += shift
            moved[6] += angle
            if not boxes_collide(moved[None], others).any():
                mine = inside[:, k]
                center = boxes[k, :3]
                points[mine, :2] = rotate_z(points[mine, :2] - center[:2], angle) + center[:2]
                points[mine, :3] += shift
                boxes[k] = moved
                break
    return points, boxes


# --- 3. global augmentation -------------------------------------------------------------


def global_augment(
    points: np.ndarray, boxes: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Flip along x (y -> -y), rotate around z, scale, translate: whole scan and all boxes."""
    points, boxes = points.copy(), boxes.copy()
    if rng.random() < 0.5:  # mirror: the left of the road becomes the right
        points[:, 1] *= -1
        boxes[:, 1] *= -1
        boxes[:, 6] *= -1
    angle = rng.uniform(-GLOBAL_ROTATION, GLOBAL_ROTATION)
    points[:, :2] = rotate_z(points[:, :2], angle)
    boxes[:, :2] = rotate_z(boxes[:, :2], angle)
    boxes[:, 6] += angle
    scale = rng.uniform(*GLOBAL_SCALING)
    points[:, :3] *= scale
    boxes[:, :6] *= scale  # centers and sizes
    shift = rng.normal(0.0, GLOBAL_TRANSLATION_STD, size=3)
    points[:, :3] += shift
    boxes[:, :3] += shift
    return points, boxes


def augment(
    points: np.ndarray,
    boxes: np.ndarray,
    names: np.ndarray,
    classes: list[str],
    database: dict[str, list[dict]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three steps of section 4.3. Boxes of other classes stay as obstacles (no noise)."""
    points, boxes, names = sample_ground_truth(points, boxes, names, database, classes, rng)
    movable = np.isin(names, classes)
    points, boxes = noise_per_object(points, boxes, movable, rng)
    points, boxes = global_augment(points, boxes, rng)
    return points, boxes, names
