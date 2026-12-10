"""PointPillars settings (Lang et al., 2019, sections 3.1 and 4.2): one config per network.

The paper trains two networks: one for cars, one for pedestrians + cyclists.

Coordinates are LiDAR (Velodyne) coordinates in meters: x forward, y left, z up.
A box is (x, y, z, l, w, h, yaw): center, length along the heading, width, height, and the
heading angle around z, counterclockwise from the x axis.
"""

from dataclasses import dataclass
import os
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
# KITTI root with training/{velodyne,calib,label_2,image_2} and ImageSets/{train,val}.txt.
# On Kaggle, point it at the read-only input folder with the KITTI_DIR environment variable.
KITTI_DIR = Path(os.environ.get("KITTI_DIR", PROJ_ROOT / "data" / "raw" / "kitti"))
# Writable folder for what we build from KITTI (object database, checkpoints).
# On Kaggle: /kaggle/working.
WORK_DIR = Path(os.environ.get("WORK_DIR", PROJ_ROOT / "data" / "interim"))


@dataclass(frozen=True)
class AnchorSpec:
    """One class and its anchor (section 4.2): size, height of the center, matching thresholds."""

    name: str  # KITTI class name, e.g. "Car"
    size: tuple[float, float, float]  # (l, w, h) in meters
    z_center: float
    pos_iou: float  # BEV IoU >= this: positive anchor
    neg_iou: float  # BEV IoU < this: negative anchor; in between: ignored


@dataclass(frozen=True)
class PillarsConfig:
    """Everything that defines one network: classes, grid, encoder and backbone sizes."""

    classes: tuple[AnchorSpec, ...]
    # (x_min, y_min, z_min, x_max, y_max, z_max). Points outside are dropped.
    point_range: tuple[float, float, float, float, float, float]
    first_stride: int  # S of Block1 (section 3.1): 2 for car, 1 for pedestrian/cyclist
    pillar_size: float = 0.16  # xy resolution in meters
    max_pillars: int = 12000  # P
    max_points: int = 100  # N
    num_features: int = 64  # C, output of the Pillar Feature Net
    anchor_rotations: tuple[float, ...] = (0.0, 1.5707963267948966)  # 0 and 90 degrees
    # Inference: detections whose center z is outside this range are dropped (x, y: the grid).
    # Not in the paper; from the authors' code (post_center_limit_range).
    post_center_z: tuple[float, float] = (-5.0, 5.0)

    @property
    def grid_size(self) -> tuple[int, int]:
        """Pseudo-image (H, W): rows along y, columns along x."""
        x_min, y_min, _, x_max, y_max, _ = self.point_range
        return round((y_max - y_min) / self.pillar_size), round((x_max - x_min) / self.pillar_size)

    @property
    def output_size(self) -> tuple[int, int]:
        """Size of the backbone output and of the anchor grid: (H / S, W / S)."""
        h, w = self.grid_size
        return h // self.first_stride, w // self.first_stride

    @property
    def anchors_per_location(self) -> int:
        """One anchor per class and per rotation at each cell of the output grid."""
        return len(self.classes) * len(self.anchor_rotations)


# Paper anchors are given as (width, length, height); stored here as (l, w, h).
CAR = AnchorSpec("Car", size=(3.9, 1.6, 1.5), z_center=-1.0, pos_iou=0.6, neg_iou=0.45)
PEDESTRIAN = AnchorSpec(
    "Pedestrian", size=(0.8, 0.6, 1.73), z_center=-0.6, pos_iou=0.5, neg_iou=0.35
)
CYCLIST = AnchorSpec("Cyclist", size=(1.76, 0.6, 1.73), z_center=-0.6, pos_iou=0.5, neg_iou=0.35)

# The ranges are those of the authors' released code (nutonomy/second.pytorch, configs
# pointpillars/{car,ped_cycle}/xyres_16.proto). The paper text rounds them; the exact values
# make the grid divide by the backbone strides (H and W must divide by 4 * S).
#   car:   paper x (0, 70.4), y (-40, 40)  -> (0, 69.12), (-39.68, 39.68): 432 x 496 cells, / 8
#   ped:   paper x (0, 48),   y (-20, 20)  -> (0, 47.36), (-19.84, 19.84): 296 x 248 cells, / 4
CAR_CONFIG = PillarsConfig(
    classes=(CAR,),
    point_range=(0.0, -39.68, -3.0, 69.12, 39.68, 1.0),
    first_stride=2,
)
PED_CYC_CONFIG = PillarsConfig(
    classes=(PEDESTRIAN, CYCLIST),
    point_range=(0.0, -19.84, -2.5, 47.36, 19.84, 0.5),
    first_stride=1,
    post_center_z=(-2.5, 0.5),
)
CONFIGS = {"car": CAR_CONFIG, "ped_cyc": PED_CYC_CONFIG}
