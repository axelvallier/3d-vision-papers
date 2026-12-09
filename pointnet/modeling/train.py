"""Train PointNet classification on a cached ModelNet split (paper supplementary C).

Usage: python -m pointnet.modeling.train --dataset ModelNet10 --epochs 100
Resume: python -m pointnet.modeling.train --resume models/<run>_last.pt
"""

import argparse
from collections.abc import Callable
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pointnet.config import MODELS_DIR, REPORTS_DIR, get_device
from pointnet.dataset import ModelNetDataset, cache_path, stratified_split
from pointnet.modeling.model import PointNetCls, orthogonality_loss
from pointnet.modeling.predict import evaluate
from pointnet.plots import plot_training_curves


@dataclass
class TrainConfig:
    """All settings of a run; saved inside every checkpoint."""

    dataset: str = "ModelNet10"
    num_points: int = 1024
    epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-3  # Adam, paper supp. C
    lr_step: int = 20  # divide lr by 2 every 20 epochs
    lr_gamma: float = 0.5
    reg_weight: float = 1e-3  # weight of eq. (2) in the loss
    dropout: float = 0.3  # keep ratio 0.7 in the paper
    val_fraction: float = 0.15  # held out from train, per class
    seed: int = 0
    run_name: str = ""


def make_loaders(cfg: TrainConfig) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Build train (augmented), val and test loaders of (B, N, 3) clouds, plus class names."""
    train_path = cache_path(cfg.dataset, "train", cfg.num_points)
    labels = np.load(train_path)["labels"]
    train_idx, val_idx = stratified_split(labels, cfg.val_fraction, cfg.seed)
    train_ds = ModelNetDataset(train_path, augment=True, indices=train_idx)
    val_ds = ModelNetDataset(train_path, augment=False, indices=val_idx)
    test_ds = ModelNetDataset(cache_path(cfg.dataset, "test", cfg.num_points))
    generator = torch.Generator().manual_seed(cfg.seed)  # reproducible shuffling
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size)
    return train_loader, val_loader, test_loader, train_ds.class_names


def train_one_epoch(
    model: PointNetCls,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    reg_weight: float,
    on_batch: Callable[[float], None] | None = None,
) -> dict[str, float]:
    """One pass over (B, N, 3) training batches; return mean loss and accuracy.

    `on_batch(loss)` is called after every optimizer step (used for the progress bar).
    """
    model.train()  # BatchNorm uses batch stats, dropout is on
    device = next(model.parameters()).device
    total_loss, correct, seen = 0.0, 0, 0
    for points, labels in loader:
        points, labels = points.to(device), labels.to(device)
        logits, feature_matrix = model(points)  # (B, num_classes), (B, 64, 64)
        loss = F.cross_entropy(logits, labels) + reg_weight * orthogonality_loss(feature_matrix)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += len(labels)
        if on_batch is not None:
            on_batch(loss.item())
    return {"loss": total_loss / seen, "acc": correct / seen}


def save_checkpoint(
    path: Path,
    model: PointNetCls,
    cfg: TrainConfig,
    class_names: list[str],
    epoch: int,
    metrics: dict[str, float],
    training_state: dict | None = None,
) -> None:
    """Save weights with what is needed to evaluate them, plus `training_state` to resume."""
    ckpt = {
        "model_state": model.state_dict(),
        "config": asdict(cfg),
        "class_names": class_names,
        "epoch": epoch,
        "metrics": metrics,
    }
    if training_state is not None:
        ckpt["training_state"] = training_state
    torch.save(ckpt, path)


def keep_csv_rows_up_to(path: Path, last_epoch: int) -> None:
    """Drop metrics.csv rows after `last_epoch` (written just before an interruption)."""
    with open(path) as f:
        rows = list(csv.reader(f))
    header, body = rows[0], [r for r in rows[1:] if int(r[0]) <= last_epoch]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header, *body])


def load_model(path: Path, device: torch.device) -> tuple[PointNetCls, dict]:
    """Rebuild a PointNetCls from a checkpoint file; return (model on device, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PointNetCls(len(ckpt["class_names"]), ckpt["config"]["dropout"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


def train(cfg: TrainConfig, resume: Path | None = None) -> Path:
    """Full run (or resumed run): train with val-based selection, then test best and last once."""
    ckpt = None
    if resume is not None:
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        cfg = TrainConfig(**ckpt["config"])  # same run, same settings as the checkpoint
    torch.manual_seed(cfg.seed)
    device = get_device()
    cfg.run_name = cfg.run_name or f"{cfg.dataset.lower()}_{time.strftime('%Y%m%d-%H%M')}"
    run_dir = REPORTS_DIR / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_path, last_path = (
        MODELS_DIR / f"{cfg.run_name}_best.pt",
        MODELS_DIR / f"{cfg.run_name}_last.pt",
    )

    train_loader, val_loader, test_loader, class_names = make_loaders(cfg)
    num_classes = len(class_names)
    model = PointNetCls(num_classes, cfg.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_step, gamma=cfg.lr_gamma
    )
    print(
        f"run={cfg.run_name} device={device} train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}"
    )

    start_epoch, best_val_acc = 1, -1.0
    if ckpt is not None:
        state = ckpt["training_state"]
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(state["optimizer"])  # Adam's running averages
        scheduler.load_state_dict(state["scheduler"])  # knows the current epoch, hence the lr
        best_val_acc = state["best_val_acc"]
        torch.set_rng_state(state["rng_cpu"])  # augmentations
        train_loader.generator.set_state(state["rng_loader"])  # batch order
        start_epoch = ckpt["epoch"] + 1
        keep_csv_rows_up_to(run_dir / "metrics.csv", ckpt["epoch"])
        print(
            f"resumed after epoch {ckpt['epoch']}: next lr={optimizer.param_groups[0]['lr']:.1e}, "
            f"best val acc so far={best_val_acc:.3f}"
        )

    fields = [
        "epoch",
        "lr",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "val_mean_class_acc",
        "seconds",
    ]
    if ckpt is None:
        with open(run_dir / "metrics.csv", "w", newline="") as f:
            csv.writer(f).writerow(fields)
    progress = Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("{task.fields[info]}"),
        TimeElapsedColumn(),
        TextColumn("eta"),
        TimeRemainingColumn(),
    )
    with progress:
        run_task = progress.add_task(
            "run      ", total=cfg.epochs, completed=start_epoch - 1, info=""
        )
        for epoch in range(start_epoch, cfg.epochs + 1):
            start = time.time()
            lr = optimizer.param_groups[0]["lr"]
            batch_task = progress.add_task(f"epoch {epoch:3d}", total=len(train_loader), info="")

            def show_loss(loss: float, task: int = batch_task) -> None:
                """Advance the epoch bar by one batch and display the current loss."""
                progress.update(task, advance=1, info=f"loss={loss:.3f}")

            tr = train_one_epoch(model, train_loader, optimizer, cfg.reg_weight, show_loss)
            va = evaluate(model, val_loader, num_classes)
            scheduler.step()
            seconds = time.time() - start
            row = [
                epoch,
                lr,
                tr["loss"],
                tr["acc"],
                va["loss"],
                va["acc"],
                va["mean_class_acc"],
                seconds,
            ]
            with open(run_dir / "metrics.csv", "a", newline="") as f:
                csv.writer(f).writerow(row)

            val_metrics = {f"val_{k}": v for k, v in va.items()}
            is_best = va["acc"] > best_val_acc
            if is_best:
                best_val_acc = va["acc"]
                save_checkpoint(best_path, model, cfg, class_names, epoch, val_metrics)
            # "last" carries the full training state, so a run can resume from it.
            training_state = {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "rng_cpu": torch.get_rng_state(),
                "rng_loader": train_loader.generator.get_state(),
            }
            save_checkpoint(last_path, model, cfg, class_names, epoch, val_metrics, training_state)

            # Printed above the bars: every epoch leaves one summary line in the terminal.
            progress.remove_task(batch_task)
            progress.console.print(
                f"epoch {epoch:3d}/{cfg.epochs} lr={lr:.1e} train loss={tr['loss']:.3f} "
                f"acc={tr['acc']:.3f} | val loss={va['loss']:.3f} acc={va['acc']:.3f} "
                f"mca={va['mean_class_acc']:.3f} | {seconds:.0f}s"
                + (" [bold green]*best[/]" if is_best else "")
            )
            progress.update(run_task, advance=1, info=f"best val acc={best_val_acc:.3f}")

    # The test set is used only now, once, on the two checkpoints chosen without it.
    results = {}
    for tag, path in (("best", best_path), ("last", last_path)):
        model, ckpt = load_model(path, device)
        results[tag] = {"epoch": ckpt["epoch"], **evaluate(model, test_loader, num_classes)}
        print(f"TEST {tag} (epoch {ckpt['epoch']}): {results[tag]}")
    (run_dir / "test_results.json").write_text(json.dumps(results, indent=2))
    plot_training_curves(run_dir / "metrics.csv", run_dir / "curves.png")
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PointNet classification.")
    for name, value in asdict(TrainConfig()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="path to a *_last.pt checkpoint; its saved settings replace all other options",
    )
    args = vars(parser.parse_args())
    resume = args.pop("resume")
    train(TrainConfig(**args), resume=resume)
