"""End-to-end test on a tiny fake KITTI folder: database, dataset, batch, model, targets, loss."""

from dataclasses import replace

import numpy as np
import torch

from pointpillars.anchors import make_anchors
from pointpillars.augment import points_in_boxes
from pointpillars.config import CAR_CONFIG
from pointpillars.dataset import KittiDataset, collate
from pointpillars.gt_database import build_database, load_database
from pointpillars.kitti import load_frame
from pointpillars.loss import pointpillars_loss
from pointpillars.model import PointPillars
from pointpillars.targets import assign_targets

CFG = replace(CAR_CONFIG, max_pillars=2000)
# Same toy calibration as test_pp_kitti: axis swap, focal 700, center (600, 180).
CALIB = (
    "P2: 700 0 600 0 0 700 180 0 0 0 1 0\n"
    "R0_rect: 1 0 0 0 1 0 0 0 1\n"
    "Tr_velo_to_cam: 0 -1 0 0 0 0 -1 0 1 0 0 0\n"
)
CARS = {"000000": (15.0, 1.0), "000001": (25.0, -2.0)}  # LiDAR x, y of each frame's car


def make_fake_kitti(root):
    """Two frames, one car each (heading forward), ground points around; train = both."""
    rng = np.random.default_rng(0)
    for sub in ("velodyne", "calib", "label_2"):
        (root / "training" / sub).mkdir(parents=True)
    for frame_id, (x, y) in CARS.items():
        ground = np.column_stack(
            [
                rng.uniform(8, 40, 3000),
                rng.uniform(-4, 4, 3000),
                np.full(3000, -1.8),
            ]  # just below the car (bottom at -1.75)
        )
        car = np.column_stack(
            [
                rng.uniform(x - 1.9, x + 1.9, 200),
                rng.uniform(y - 0.7, y + 0.7, 200),
                rng.uniform(-1.7, -0.3, 200),
            ]
        )
        scan = np.column_stack([np.vstack([ground, car]), rng.uniform(0, 1, 3200)])
        scan.astype(np.float32).tofile(root / "training" / "velodyne" / f"{frame_id}.bin")
        (root / "training" / "calib" / f"{frame_id}.txt").write_text(CALIB)
        # Camera frame: location = (-y, -bottom_z, x), rotation_y = -pi/2 for yaw 0.
        (root / "training" / "label_2" / f"{frame_id}.txt").write_text(
            f"Car 0.00 0 0 500 150 700 250 1.50 1.60 3.90 {-y} 1.75 {x} -1.5708\n"
            "DontCare -1 -1 -10 0 0 50 50 -1 -1 -1 -1000 -1000 -1000 -10\n"
        )
    (root / "ImageSets").mkdir()
    (root / "ImageSets" / "train.txt").write_text("000000\n000001\n")
    (root / "ImageSets" / "val.txt").write_text("000001\n")
    return root


def test_load_frame_keeps_the_car(tmp_path):
    """The car's label lands on its points, and the camera-view filter keeps them."""
    root = make_fake_kitti(tmp_path)
    frame = load_frame(root, "000000")
    car = frame.labels.boxes_lidar[0]
    np.testing.assert_allclose(car[:3], [15.0, 1.0, -1.0], atol=1e-4)
    assert points_in_boxes(frame.points, car[None]).sum() == 200


def test_database_then_augmented_batch_then_loss(tmp_path):
    """Build the database, read an augmented training batch, run model + targets + loss."""
    root = make_fake_kitti(tmp_path)
    db_path = build_database(root, tmp_path / "db.pkl")
    database = load_database(db_path)
    assert len(database["Car"]) == 2 and "DontCare" not in database
    assert len(database["Car"][0]["points"]) == 200

    train = KittiDataset(CFG, "train", root, database)
    item = train[0]
    # Frame 0 has its own car; the other frame's car is pasted (the copy of its own collides).
    assert len(item["gt_boxes"]) == 2 and item["gt_classes"].tolist() == [0, 0]
    val = KittiDataset(CFG, "val", root)
    assert len(val) == 1 and len(val[0]["gt_boxes"]) == 1

    batch = collate([train[0], train[1]])
    assert batch["pillars"].shape == (2, CFG.max_pillars, CFG.max_points, 4)

    model = PointPillars(CFG)
    preds = model(batch["pillars"], batch["num_points"], batch["coords"])
    anchors = make_anchors(CFG)
    targets = [
        assign_targets(anchors["anchors"], anchors["pos_iou"], anchors["neg_iou"], boxes, classes)
        for boxes, classes in zip(batch["gt_boxes"], batch["gt_classes"])
    ]
    labels = torch.stack([t[0] for t in targets])
    box_targets = torch.stack([t[1] for t in targets])
    assert ((labels > 0).sum(dim=1) >= 2).all()  # every car has at least one positive anchor
    loss = pointpillars_loss(preds, labels, box_targets, anchors["anchors"])
    assert torch.isfinite(loss["total"])
    loss["total"].backward()


def test_inference_and_evaluation_run_on_the_fake_folder(tmp_path):
    """Untrained model on the val split: predictions, KITTI conversion and AP all run.

    (No training here: only inference with random weights, so the AP is meaningless.)
    """
    from torch.utils.data import DataLoader

    from pointpillars.evaluate import kitti_ap
    from pointpillars.train import run_inference

    root = make_fake_kitti(tmp_path)
    loader = DataLoader(KittiDataset(CFG, "val", root), batch_size=2, collate_fn=collate)
    model = PointPillars(CFG)
    anchors = make_anchors(CFG)
    frames = run_inference(model, loader, anchors)
    assert len(frames) == 1
    assert frames[0].gt_names.tolist() == ["Car"]  # DontCare dropped
    assert len(frames[0].dt_boxes) <= 300
    ap = kitti_ap(frames, ["Car"])
    assert set(ap["Car"]) == {"bev", "3d"} and len(ap["Car"]["3d"]) == 3
