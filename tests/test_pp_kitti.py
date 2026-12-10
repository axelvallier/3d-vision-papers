"""Tests for KITTI parsing and the camera -> LiDAR box conversion."""

import numpy as np

from pointpillars.kitti import Calib, camera_fov_mask, read_calib, read_labels

# Toy calibration: LiDAR (x fwd, y left, z up) -> camera (x right, y down, z fwd) is just an
# axis swap, no rectification, pinhole camera with focal 700 and center (600, 180).
VELO_TO_CAM = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], dtype=float)
P2 = np.array([[700, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]], dtype=float)


def write_calib(path):
    """Write the toy calibration in KITTI's text format."""
    flat = lambda m: " ".join(str(v) for v in m.flatten())
    lines = [
        f"P0: {flat(P2)}",
        f"P2: {flat(P2)}",
        f"R0_rect: {flat(np.eye(3))}",
        f"Tr_velo_to_cam: {flat(VELO_TO_CAM)}",
        f"Tr_imu_to_velo: {flat(np.eye(3, 4))}",
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_read_calib_shapes(tmp_path):
    """P2 is (3, 4), the two others are padded to (4, 4)."""
    calib = read_calib(write_calib(tmp_path / "calib.txt"))
    assert calib.P2.shape == (3, 4)
    assert calib.R0_rect.shape == calib.Tr_velo_to_cam.shape == (4, 4)
    np.testing.assert_array_equal(calib.Tr_velo_to_cam[:3], VELO_TO_CAM)


def test_label_to_lidar_box(tmp_path):
    """A car 10 m ahead, 2 m to the left, heading forward: center z = bottom + h/2, yaw 0.

    In the camera frame its bottom center is (-2, 1.75, 10) and rotation_y = -pi/2.
    A second car heading to the left (LiDAR +y) has rotation_y = -pi, so yaw = pi/2.
    """
    calib = read_calib(write_calib(tmp_path / "calib.txt"))
    label = tmp_path / "label.txt"
    label.write_text(
        "Car 0.00 0 -1.57 500 150 700 250 1.50 1.60 3.90 -2.00 1.75 10.00 -1.5708\n"
        "Car 0.00 1 0.00 100 150 300 250 1.50 1.60 3.90 0.00 1.73 20.00 -3.1416\n"
        "DontCare -1 -1 -10 0 0 50 50 -1 -1 -1 -1000 -1000 -1000 -10\n"
    )
    labels = read_labels(label, calib)
    assert list(labels.names) == ["Car", "Car", "DontCare"]
    np.testing.assert_allclose(
        labels.boxes_lidar[0], [10.0, 2.0, -1.0, 3.9, 1.6, 1.5, 0.0], atol=1e-4
    )
    np.testing.assert_allclose(labels.boxes_lidar[1, :3], [20.0, 0.0, -0.98], atol=1e-4)
    np.testing.assert_allclose(labels.boxes_lidar[1, 6], np.pi / 2, atol=1e-4)
    assert labels.occluded[1] == 1
    np.testing.assert_array_equal(labels.bbox[0], [500, 150, 700, 250])


def test_empty_label_file(tmp_path):
    """A frame with no objects gives empty arrays with the right number of columns."""
    calib = read_calib(write_calib(tmp_path / "calib.txt"))
    (tmp_path / "label.txt").write_text("")
    labels = read_labels(tmp_path / "label.txt", calib)
    assert len(labels.names) == 0 and labels.boxes_lidar.shape == (0, 7)


def test_camera_fov_mask():
    """Ahead: kept. Behind the car, or far to the side: dropped."""
    calib = Calib(P2=P2, R0_rect=np.eye(4), Tr_velo_to_cam=np.vstack([VELO_TO_CAM, [0, 0, 0, 1]]))
    points = np.array([[10, 0, 0, 1], [-10, 0, 0, 1], [10, 50, 0, 1]], dtype=np.float32)
    mask = camera_fov_mask(points, calib, image_size=(1242, 375))
    np.testing.assert_array_equal(mask, [True, False, False])
