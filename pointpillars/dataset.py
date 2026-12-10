"""KITTI dataset for PointPillars: one item = one scan, augmented (train) and turned into the
dense pillar tensor of section 2.1, with its ground-truth boxes."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from pointpillars.augment import augment
from pointpillars.config import KITTI_DIR, PillarsConfig
from pointpillars.kitti import load_frame, read_split
from pointpillars.pillars import pillarize


class KittiDataset(Dataset):
    """Scans of one split. With a database, training scans get the section 4.3 augmentation."""

    def __init__(
        self,
        cfg: PillarsConfig,
        split: str,
        root: Path = KITTI_DIR,
        database: dict[str, list[dict]] | None = None,
        frame_ids: list[str] | None = None,
    ):
        """database=None: no augmentation (validation). frame_ids: use these frames instead
        of the whole split (e.g. a handful of frames to check that the model can overfit)."""
        self.cfg = cfg
        self.root = root
        self.frame_ids = frame_ids if frame_ids is not None else read_split(root, split)
        self.database = database
        self.classes = [spec.name for spec in cfg.classes]

    def __len__(self) -> int:
        """Number of scans in the split."""
        return len(self.frame_ids)

    def __getitem__(self, index: int) -> dict:
        """Pillars (P, N, 4), num_points (P,), coords (P, 2), gt_boxes (G, 7), gt_classes (G,)."""
        frame = load_frame(self.root, self.frame_ids[index])
        keep = frame.labels.names != "DontCare"
        points = frame.points
        boxes = frame.labels.boxes_lidar[keep]
        names = frame.labels.names[keep]

        if self.database is not None:
            rng = np.random.default_rng()  # fresh randomness for every scan and epoch
            points, boxes, names = augment(points, boxes, names, self.classes, self.database, rng)
        else:
            rng = np.random.default_rng(index)  # validation: same pillars every time

        # Targets: the network's classes only, with their center inside the grid. Other
        # classes (e.g. Van for the car network) stay in the scan as plain points.
        x_min, y_min, _, x_max, y_max, _ = self.cfg.point_range
        in_range = (
            (boxes[:, 0] >= x_min) & (boxes[:, 0] < x_max)
            & (boxes[:, 1] >= y_min) & (boxes[:, 1] < y_max)
        )  # fmt: skip
        target = np.isin(names, self.classes) & in_range
        gt_classes = np.array([self.classes.index(n) for n in names[target]], dtype=np.int64)

        pillars, num_points, coords = pillarize(points.astype(np.float32), self.cfg, rng)
        return {
            "frame_id": frame.frame_id,
            "pillars": torch.from_numpy(pillars),
            "num_points": torch.from_numpy(num_points),
            "coords": torch.from_numpy(coords),
            "gt_boxes": torch.from_numpy(boxes[target].astype(np.float32)),
            "gt_classes": torch.from_numpy(gt_classes),
        }


def collate(items: list[dict]) -> dict:
    """Stack the dense pillar tensors into (B, P, N, 4) etc.; boxes stay one tensor per scan,
    since each scan has its own number of objects."""
    return {
        "frame_id": [item["frame_id"] for item in items],
        "pillars": torch.stack([item["pillars"] for item in items]),
        "num_points": torch.stack([item["num_points"] for item in items]),
        "coords": torch.stack([item["coords"] for item in items]),
        "gt_boxes": [item["gt_boxes"] for item in items],
        "gt_classes": [item["gt_classes"] for item in items],
    }
