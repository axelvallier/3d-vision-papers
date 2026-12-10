"""Section 2.1, first half: group the points of a scan into pillars (dense (P, N, 4) tensor).

This runs on the CPU in the data loader, one scan at a time. The learned part (decoration to
D = 9 and the simplified PointNet) runs on the GPU in model.PillarFeatureNet.
"""

import numpy as np

from pointpillars.config import PillarsConfig


def pillarize(
    points: np.ndarray, cfg: PillarsConfig, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scan (M, 4) -> pillars (P, N, 4), num_points (P,), coords (P, 2) as (row, col).

    Section 2.1: a pillar with more than N points, or a scan with more than P non-empty
    pillars, is randomly sampled; with too little data, zero padding is applied. Padding
    pillars have num_points = 0 and coords (0, 0): they have no place on the grid.
    """
    x_min, y_min, z_min, x_max, y_max, z_max = cfg.point_range
    height, width = cfg.grid_size
    inside = (
        (points[:, 0] >= x_min) & (points[:, 0] < x_max)
        & (points[:, 1] >= y_min) & (points[:, 1] < y_max)
        & (points[:, 2] >= z_min) & (points[:, 2] < z_max)
    )  # fmt: skip
    points = points[inside]
    # Shuffling first makes "keep the first N points of each pillar" a random sample.
    points = points[rng.permutation(len(points))]

    col = ((points[:, 0] - x_min) / cfg.pillar_size).astype(np.int64)
    row = ((points[:, 1] - y_min) / cfg.pillar_size).astype(np.int64)
    # Guard against float rounding right at the upper bound.
    col, row = np.minimum(col, width - 1), np.minimum(row, height - 1)
    cell = row * width + col  # one integer id per grid cell

    # Sort points by cell (stable keeps the shuffled order inside a cell), then find each
    # cell's run of points: pillar_id says which pillar a point is in, rank its index there.
    order = np.argsort(cell, kind="stable")
    points, cell = points[order], cell[order]
    cells, first, counts = np.unique(cell, return_index=True, return_counts=True)
    pillar_id = np.repeat(np.arange(len(cells)), counts)
    rank = np.arange(len(points)) - first[pillar_id]

    if len(cells) > cfg.max_pillars:  # too many pillars: keep a random subset of P
        kept = rng.choice(len(cells), cfg.max_pillars, replace=False)
        new_id = np.full(len(cells), -1)
        new_id[kept] = np.arange(cfg.max_pillars)
        cells, counts = cells[kept], counts[kept]
        pillar_id = new_id[pillar_id]
    else:
        pillar_id = pillar_id.copy()

    keep = (pillar_id >= 0) & (rank < cfg.max_points)
    pillars = np.zeros((cfg.max_pillars, cfg.max_points, points.shape[1]), dtype=np.float32)
    pillars[pillar_id[keep], rank[keep]] = points[keep]
    num_points = np.zeros(cfg.max_pillars, dtype=np.int64)
    num_points[: len(cells)] = np.minimum(counts, cfg.max_points)
    coords = np.zeros((cfg.max_pillars, 2), dtype=np.int64)
    coords[: len(cells)] = np.column_stack([cells // width, cells % width])  # (row, col)
    return pillars, num_points, coords
