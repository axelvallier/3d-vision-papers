"""ModelNet: meshes (.off) -> fixed-size point clouds cached as .npz, and a PyTorch Dataset."""

import argparse
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from pointnet.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from pointnet.features import augment

MODELNET_URLS = {
    "ModelNet10": "https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip",
}


def download_modelnet(name: str = "ModelNet10") -> Path:
    """Download and extract the .off meshes of a ModelNet archive into data/raw, skip if present."""
    out_dir = RAW_DATA_DIR / name
    if out_dir.exists():
        return out_dir
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DATA_DIR / f"{name}.zip"
    if not zip_path.exists():
        print(f"Downloading {name} (slow academic server, expect ~10 min)...")
        urllib.request.urlretrieve(MODELNET_URLS[name], zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        # Only extract meshes; skip macOS junk and refuse paths escaping data/raw.
        members = [
            m for m in archive.namelist() if m.startswith(f"{name}/") and m.endswith(".off")
        ]
        if any(".." in Path(m).parts for m in members):
            raise ValueError("Archive contains unsafe paths")
        archive.extractall(RAW_DATA_DIR, members=members)
    return out_dir


def read_off(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse an .off mesh into vertices (V, 3) float32 and triangle indices (F, 3) int64."""
    text = path.read_text()
    if not text.startswith("OFF"):
        raise ValueError(f"Not an OFF file: {path}")
    # Dropping the 3 letters handles both "OFF\n12 8 0" and the malformed "OFF12 8 0" header.
    values = np.fromstring(text[3:], sep=" ")
    num_vertices, num_faces = int(values[0]), int(values[1])
    start = 3 + 3 * num_vertices  # 3 header counts, then x y z per vertex, then faces
    vertices = values[3:start].reshape(num_vertices, 3)
    faces = values[start : start + 4 * num_faces].reshape(num_faces, 4)  # rows: "3 i j k"
    if not np.all(faces[:, 0] == 3):
        raise ValueError(f"Non-triangular faces in {path}")
    return vertices.astype(np.float32), faces[:, 1:].astype(np.int64)


def sample_points(
    vertices: np.ndarray, faces: np.ndarray, num_points: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample (N, 3) points uniformly on the mesh surface from vertices (V, 3) and faces (F, 3)."""
    triangles = vertices[faces].astype(np.float64)  # (F, 3 corners, 3 coords)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]  # each (F, 3)
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)  # (F,)
    # Pick a triangle per point, with probability proportional to its area.
    idx = rng.choice(len(faces), size=num_points, p=areas / areas.sum())  # (N,)
    # Uniform point inside each picked triangle (square-root trick, no clustering at corners).
    r1 = np.sqrt(rng.random((num_points, 1)))  # (N, 1)
    r2 = rng.random((num_points, 1))  # (N, 1)
    points = (1 - r1) * a[idx] + r1 * (1 - r2) * b[idx] + r1 * r2 * c[idx]  # (N, 3)
    return points.astype(np.float32)


def normalize_points(points: np.ndarray) -> np.ndarray:
    """Center a cloud (N, 3) on its centroid and scale it into the unit sphere, returns (N, 3)."""
    centered = points - points.mean(axis=0)
    return centered / np.linalg.norm(centered, axis=1).max()


def process_split(name: str, split: str, num_points: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Turn every mesh of a split into a normalized cloud: points (M, N, 3), labels (M,)."""
    root = RAW_DATA_DIR / name
    class_names = sorted(p.name for p in root.iterdir() if p.is_dir())
    files = sorted(root.glob(f"*/{split}/*.off"))
    rng = np.random.default_rng(seed)
    points = np.empty((len(files), num_points, 3), dtype=np.float32)
    labels = np.empty(len(files), dtype=np.int64)
    for i, path in enumerate(tqdm(files, desc=f"{name} {split}")):
        vertices, faces = read_off(path)
        points[i] = normalize_points(sample_points(vertices, faces, num_points, rng))
        labels[i] = class_names.index(path.parent.parent.name)
    return {
        "points": points,
        "labels": labels,
        "class_names": np.array(class_names),
        "files": np.array([str(p.relative_to(RAW_DATA_DIR)) for p in files]),
    }


def cache_path(name: str, split: str, num_points: int) -> Path:
    """Return the .npz cache path of a split, e.g. data/processed/ModelNet10_train_1024.npz."""
    return PROCESSED_DATA_DIR / f"{name}_{split}_{num_points}.npz"


def build_cache(name: str = "ModelNet10", num_points: int = 1024, seed: int = 0) -> None:
    """Download if needed, then preprocess train and test splits into .npz caches (skip if present)."""
    download_modelnet(name)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for offset, split in enumerate(["train", "test"]):
        path = cache_path(name, split, num_points)
        if path.exists():
            print(f"Cache already exists: {path}")
            continue
        # Different seed per split so train and test sampling are independent.
        np.savez(path, **process_split(name, split, num_points, seed + offset))
        print(f"Saved {path}")


def export_examples(name: str = "ModelNet10", num_points: int = 1024) -> None:
    """Save the first test cloud of each class as its own (N, 3) .npy in data/interim for viewing."""
    data = np.load(cache_path(name, "test", num_points))
    out_dir = INTERIM_DATA_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, class_name in enumerate(data["class_names"]):
        i = int(np.flatnonzero(data["labels"] == label)[0])
        stem = Path(str(data["files"][i])).stem  # e.g. chair_0890, same name as the raw .off
        np.save(out_dir / f"{stem}.npy", data["points"][i])
        print(f"{out_dir / stem}.npy  <->  {RAW_DATA_DIR / str(data['files'][i])}")


def stratified_split(
    labels: np.ndarray, val_fraction: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split object indices per class into (train_idx, val_idx), from labels (M,)."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for label in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == label))
        n_val = round(val_fraction * len(idx))  # same fraction in every class
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(val_idx))


class ModelNetDataset(Dataset):
    """PyTorch view of a cached split: item i is (points (N, 3) float32, label () int64)."""

    def __init__(self, path: Path, augment: bool = False, indices: np.ndarray | None = None):
        """Load a .npz cache in memory, optionally keep only `indices`; `augment` for training."""
        data = np.load(path)
        keep = np.arange(len(data["labels"])) if indices is None else indices
        self.points = torch.from_numpy(data["points"][keep])  # (M, N, 3)
        self.labels = torch.from_numpy(data["labels"][keep])  # (M,)
        self.class_names = data["class_names"].tolist()
        self.files = data["files"][keep].tolist()
        self.augment = augment

    def __len__(self) -> int:
        """Number of objects M in the split."""
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cloud i (N, 3), freshly augmented if enabled, and its label ()."""
        points = self.points[i]
        if self.augment:
            points = augment(points)
        return points, self.labels[i]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="ModelNet10", choices=list(MODELNET_URLS))
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build_cache(args.name, args.num_points, args.seed)
    export_examples(args.name, args.num_points)
