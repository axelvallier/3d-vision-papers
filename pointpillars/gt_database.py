"""Section 4.3: "a lookup table of the ground truth 3D boxes for all classes and the associated
point clouds that falls inside these 3D boxes", built once from the training split.

Only the train split is used, never val: pasting val objects into training scans would leak
validation data into training.

    python -m pointpillars.gt_database     # writes WORK_DIR/kitti_gt_database_train.pkl
"""

from pathlib import Path
import pickle

import numpy as np
from tqdm import tqdm

from pointpillars.augment import MIN_POINTS_TO_SAMPLE, points_in_boxes
from pointpillars.config import KITTI_DIR, WORK_DIR
from pointpillars.kitti import difficulty, load_frame, read_split


def database_path(work_dir: Path = WORK_DIR) -> Path:
    """Where the train-split database is stored."""
    return work_dir / "kitti_gt_database_train.pkl"


def build_database(root: Path = KITTI_DIR, out_path: Path | None = None) -> Path:
    """Cut every labeled object out of the train scans: {class: [{box, points, ...}]}.

    Points are stored relative to the box center, so an object can be pasted back anywhere.
    """
    out_path = out_path or database_path()
    database: dict[str, list[dict]] = {}
    for frame_id in tqdm(read_split(root, "train"), desc="gt database"):
        frame = load_frame(root, frame_id)
        labels = frame.labels
        keep = labels.names != "DontCare"
        boxes = labels.boxes_lidar[keep]
        inside = points_in_boxes(frame.points, boxes)  # (M, K)
        for k, (name, level) in enumerate(zip(labels.names[keep], difficulty(labels)[keep])):
            obj_points = frame.points[inside[:, k]].copy()
            obj_points[:, :3] -= boxes[k, :3]
            database.setdefault(str(name), []).append(
                {
                    "frame_id": frame_id,
                    "box": boxes[k].astype(np.float32),
                    "points": obj_points.astype(np.float32),
                    "difficulty": int(level),
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(database, f)
    return out_path


def load_database(path: Path | None = None) -> dict[str, list[dict]]:
    """Load the database, keeping objects with >= 5 points and a KITTI difficulty level.

    Both filters come from the authors' code (min_num_point_pairs 5, removed_difficulties -1):
    an object with almost no points teaches nothing once pasted.
    """
    with open(path or database_path(), "rb") as f:
        database = pickle.load(f)
    return {
        name: [
            o
            for o in objects
            if len(o["points"]) >= MIN_POINTS_TO_SAMPLE and o["difficulty"] != -1
        ]
        for name, objects in database.items()
    }


if __name__ == "__main__":
    print(f"Saved {build_database()}")
