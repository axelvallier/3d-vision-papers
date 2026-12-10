"""Bird's eye view of a scan with boxes: to check labels on real data, then to show detections."""

import matplotlib.pyplot as plt
import numpy as np

from pointpillars.augment import bev_corners


def plot_bev(
    points: np.ndarray,
    boxes: dict[str, np.ndarray],
    point_range: tuple[float, ...] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Points (M, >=3) seen from above, colored by height; boxes {legend: (K, 7)} drawn as
    rectangles with a line from the center to the front (the heading)."""
    ax = ax or plt.subplots(figsize=(10, 10))[1]
    ax.scatter(points[:, 0], points[:, 1], s=0.3, c=points[:, 2], cmap="viridis")
    for color, (label, b) in zip(("red", "cyan", "orange", "magenta"), boxes.items()):
        b = np.asarray(b, dtype=np.float64).reshape(-1, 7)
        for k, corners in enumerate(bev_corners(b)):
            closed = np.vstack([corners, corners[:1]])
            ax.plot(closed[:, 0], closed[:, 1], color=color, lw=1, label=label if k == 0 else None)
            front = b[k, :2] + b[k, 3] / 2 * np.array([np.cos(b[k, 6]), np.sin(b[k, 6])])
            ax.plot([b[k, 0], front[0]], [b[k, 1], front[1]], color=color, lw=1)
    if point_range is not None:
        ax.set_xlim(point_range[0], point_range[3])
        ax.set_ylim(point_range[1], point_range[4])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, forward)")
    ax.set_ylabel("y (m, left)")
    if boxes:
        ax.legend(loc="upper right")
    return ax
