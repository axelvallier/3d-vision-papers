"""KITTI 3D object files: LiDAR scans, calibration, labels, and camera -> LiDAR conversion.

KITTI labels live in the rectified camera frame (x right, y down, z forward), with the box
location at the bottom center. The network works in the LiDAR frame (x forward, y left, z up)
with the box center. Getting this conversion wrong gives no error, only a model that learns
nothing, so it is tested on its own.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Calib:
    """Matrices of one frame's calib file, padded to 4x4 where it helps chaining them."""

    P2: np.ndarray  # (3, 4) projection of rectified camera coordinates onto image 2
    R0_rect: np.ndarray  # (4, 4) rectification rotation
    Tr_velo_to_cam: np.ndarray  # (4, 4) LiDAR -> (unrectified) camera

    @property
    def velo_to_rect(self) -> np.ndarray:
        """(4, 4) LiDAR -> rectified camera."""
        return self.R0_rect @ self.Tr_velo_to_cam


@dataclass
class Labels:
    """Objects of one frame's label file, one row per object."""

    names: np.ndarray  # (K,) class names, e.g. "Car", "Pedestrian", "DontCare"
    truncated: np.ndarray  # (K,) 0 (fully in image) to 1 (leaving the image)
    occluded: np.ndarray  # (K,) 0 visible, 1 partly, 2 largely occluded, 3 unknown
    bbox: np.ndarray  # (K, 4) 2D box in image 2: left, top, right, bottom (pixels)
    boxes_lidar: np.ndarray  # (K, 7) (x, y, z, l, w, h, yaw) in the LiDAR frame


def read_velodyne(path: Path) -> np.ndarray:
    """Scan (M, 4) float32: x, y, z, reflectance."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def _to_4x4(matrix: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[: matrix.shape[0], : matrix.shape[1]] = matrix
    return out


def read_calib(path: Path) -> Calib:
    """Parse the 'key: values' lines of a calib file."""
    values = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            key, numbers = line.split(":", 1)
            values[key] = np.array(numbers.split(), dtype=np.float64)
    return Calib(
        P2=values["P2"].reshape(3, 4),
        R0_rect=_to_4x4(values["R0_rect"].reshape(3, 3)),
        Tr_velo_to_cam=_to_4x4(values["Tr_velo_to_cam"].reshape(3, 4)),
    )


def camera_to_lidar_boxes(
    location: np.ndarray, dims_hwl: np.ndarray, rotation_y: np.ndarray, calib: Calib
) -> np.ndarray:
    """KITTI camera boxes -> LiDAR boxes (K, 7) (x, y, z, l, w, h, yaw).

    location (K, 3): bottom center in rectified camera coordinates.
    dims_hwl (K, 3): height, width, length (the order of the label file).
    rotation_y (K,): rotation around the camera's y axis (pointing down).
    """
    homogeneous = np.hstack([location, np.ones((len(location), 1))])  # (K, 4)
    center = (homogeneous @ np.linalg.inv(calib.velo_to_rect).T)[:, :3]  # (K, 3) in LiDAR
    h, w, l = dims_hwl[:, 0], dims_hwl[:, 1], dims_hwl[:, 2]
    center[:, 2] += h / 2  # bottom center -> box center (LiDAR z points up)
    # Camera yaw turns around y (down) starting from x (right); LiDAR yaw turns around z (up)
    # starting from x (forward). Camera x = -LiDAR y, hence the -pi/2 and the sign flip.
    yaw = -rotation_y - np.pi / 2
    return np.column_stack([center, l, w, h, yaw]).astype(np.float32)


def read_labels(path: Path, calib: Calib) -> Labels:
    """Parse a label_2 file (15 values per line) and convert its boxes to the LiDAR frame."""
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        empty = np.zeros((0,))
        return Labels(np.array([], dtype=str), empty, empty, np.zeros((0, 4)), np.zeros((0, 7)))
    names = np.array([r[0] for r in rows])
    numbers = np.array([r[1:15] for r in rows], dtype=np.float64)  # (K, 14)
    return Labels(
        names=names,
        truncated=numbers[:, 0],
        occluded=numbers[:, 1].astype(int),
        bbox=numbers[:, 3:7],
        boxes_lidar=camera_to_lidar_boxes(
            numbers[:, 10:13], numbers[:, 7:10], numbers[:, 13], calib
        ),
    )


def camera_fov_mask(points: np.ndarray, calib: Calib, image_size: tuple[int, int]) -> np.ndarray:
    """(M,) True for points that project inside image 2 (section 4.1: only those are used).

    image_size is (width, height). KITTI images are about 1242 x 375 but vary slightly by frame.
    """
    homogeneous = np.hstack([points[:, :3], np.ones((len(points), 1))])
    rect = homogeneous @ calib.velo_to_rect.T  # (M, 4) rectified camera coordinates
    pixels = rect @ calib.P2.T  # (M, 3)
    depth = pixels[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = pixels[:, 0] / depth, pixels[:, 1] / depth
    width, height = image_size
    return (depth > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)


# KITTI difficulty levels (devkit): min 2D box height (px), max occlusion, max truncation.
DIFFICULTY_LIMITS = {0: (40, 0, 0.15), 1: (25, 1, 0.30), 2: (25, 2, 0.50)}  # easy, moderate, hard


def difficulty(labels: Labels) -> np.ndarray:
    """(K,) 0 easy, 1 moderate, 2 hard, -1 for objects too small or hidden for any level."""
    height = labels.bbox[:, 3] - labels.bbox[:, 1]
    out = np.full(len(height), -1)
    for level in (2, 1, 0):  # hardest first, so the easiest level that fits wins
        min_height, max_occlusion, max_truncation = DIFFICULTY_LIMITS[level]
        fits = (
            (height >= min_height)
            & (labels.occluded <= max_occlusion)
            & (labels.truncated <= max_truncation)
        )
        out[fits] = level
    return out


def read_split(root: Path, split: str) -> list[str]:
    """Frame ids of ImageSets/{split}.txt: the 3712 / 3769 train / val split of [1] (4.1)."""
    return (root / "ImageSets" / f"{split}.txt").read_text().split()


@dataclass
class Frame:
    """One KITTI frame, ready for the network: points inside the camera view, labels, calib."""

    frame_id: str
    points: np.ndarray  # (M, 4)
    labels: Labels
    calib: Calib


DEFAULT_IMAGE_SIZE = (1242, 375)  # most common KITTI image size, used if image_2 is missing


def image_size(root: Path, frame_id: str) -> tuple[int, int]:
    """(width, height) of image 2 of a frame, read from the PNG header only."""
    path = root / "training" / "image_2" / f"{frame_id}.png"
    if not path.exists():
        return DEFAULT_IMAGE_SIZE
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def load_annotations(root: Path, frame_id: str) -> tuple[Labels, Calib, tuple[int, int]]:
    """Labels, calib and image size of a frame, without its scan (for evaluation)."""
    base = root / "training"
    calib = read_calib(base / "calib" / f"{frame_id}.txt")
    labels = read_labels(base / "label_2" / f"{frame_id}.txt", calib)
    return labels, calib, image_size(root, frame_id)


def load_frame(root: Path, frame_id: str) -> Frame:
    """Read scan, calib and labels of training/{frame_id}, keep the points seen by camera 2."""
    labels, calib, size = load_annotations(root, frame_id)
    points = read_velodyne(root / "training" / "velodyne" / f"{frame_id}.bin")
    points = points[camera_fov_mask(points, calib, size)]
    return Frame(frame_id, points, labels, calib)
