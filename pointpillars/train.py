"""Train PointPillars on KITTI train, then measure AP on val (sections 3.2, 4.1, 5).

Section 3.2: Adam, initial learning rate 2e-4, multiplied by 0.8 every 15 epochs, 160 epochs;
section 3.2: batch size 2 for the validation-set experiments. From the authors' code (not in
the paper): Adam weight decay 1e-4 and gradient norm clipped at 10.

    python -m pointpillars.gt_database                           # once, before training
    python -m pointpillars.train --network car                   # full run
    python -m pointpillars.train --resume <run_dir>/last.pt      # continue a stopped run
    python -m pointpillars.train --network car --overfit 8 --epochs 400 --lr-decay 1.0
    torchrun --standalone --nproc_per_node 2 -m pointpillars.train --network car   # 2 GPUs

Overfit mode trains on the first N train frames without augmentation and evaluates on the
same frames: a correct pipeline drives the loss down and finds almost every box. Keep the
learning rate constant there (--lr-decay 1.0): the paper's decay every 15 epochs assumes
epochs of ~1856 steps, not 4.

On 2 GPUs (torchrun), each GPU takes one scan of the batch of 2. Gradients are averaged across
GPUs and BatchNorm statistics are computed over both scans (SyncBatchNorm): the same
computation as a batch of 2 on one GPU, about twice as fast.
"""

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from pointnet.config import get_device
from pointpillars.anchors import make_anchors
from pointpillars.config import CONFIGS, KITTI_DIR, WORK_DIR, PillarsConfig
from pointpillars.dataset import KittiDataset, collate
from pointpillars.evaluate import (
    FrameResult,
    detections_in_image,
    format_ap,
    kitti_ap,
    overfit_report,
)
from pointpillars.gt_database import load_database
from pointpillars.kitti import load_annotations, read_split
from pointpillars.loss import pointpillars_loss
from pointpillars.model import PointPillars
from pointpillars.predict import predict_boxes
from pointpillars.targets import assign_targets


@dataclass
class TrainConfig:
    """All settings of a run; saved inside every checkpoint."""

    network: str = "car"  # "car" or "ped_cyc" (section 4.1: one network each)
    epochs: int = 160
    batch_size: int = 2
    lr: float = 2e-4
    lr_decay: float = 0.8
    lr_decay_epochs: int = 15
    weight_decay: float = 1e-4  # authors' code
    grad_clip: float = 10.0  # authors' code
    num_workers: int = 4
    eval_every: int = 0  # evaluate on val every N epochs; 0: only at the end
    overfit: int = 0  # > 0: train and evaluate on the first N train frames, no augmentation
    log_every: int = 50  # print the running loss every N steps
    seed: int = 0
    run_name: str = ""
    # > 0: stop cleanly (checkpoint saved, no evaluation) when the next epoch would end after
    # this many hours in this session, so that a Kaggle session (12 h max) ends on its own and
    # keeps its output; the run then continues with --resume.
    max_hours: float = 0.0


def make_loaders(
    cfg: TrainConfig, pcfg: PillarsConfig, world_size: int = 1
) -> tuple[DataLoader, DataLoader]:
    """Train loader (augmented with the ground-truth database) and val loader.

    With world_size GPUs, each process loads batch_size / world_size scans per step from its
    own share of the training set, with num_workers / world_size loading processes.
    """
    if cfg.overfit:
        frames = read_split(KITTI_DIR, "train")[: cfg.overfit]
        train_ds = KittiDataset(pcfg, "train", frame_ids=frames)
        val_ds = KittiDataset(pcfg, "train", frame_ids=frames)
    else:
        train_ds = KittiDataset(pcfg, "train", database=load_database())
        val_ds = KittiDataset(pcfg, "val")
    if cfg.batch_size % world_size:
        raise ValueError(f"batch size {cfg.batch_size} cannot be split across {world_size} GPUs")
    common = {"num_workers": max(1, cfg.num_workers // world_size), "collate_fn": collate}
    if world_size > 1:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size // world_size,
            sampler=DistributedSampler(train_ds, shuffle=True, drop_last=True),
            drop_last=True,
            **common,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, **common
        )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, **common)
    return train_loader, val_loader


def compute_targets(
    batch: dict, anchors: dict[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Labels (B, A) and box targets (B, A, 7) of a batch (targets.py, one scan at a time)."""
    labels, box_targets = [], []
    for boxes, classes in zip(batch["gt_boxes"], batch["gt_classes"]):
        lab, tgt = assign_targets(
            anchors["anchors"],
            anchors["pos_iou"],
            anchors["neg_iou"],
            boxes.to(device),
            classes.to(device),
        )
        labels.append(lab)
        box_targets.append(tgt)
    return torch.stack(labels), torch.stack(box_targets)


def forward(model: PointPillars, batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """Run the network on a collated batch."""
    return model(
        batch["pillars"].to(device), batch["num_points"].to(device), batch["coords"].to(device)
    )


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    anchors: dict[str, torch.Tensor],
    cfg: TrainConfig,
    epoch: int,
    verbose: bool = True,
) -> dict[str, float]:
    """One pass over the training scans; return the mean of each loss part.

    model is a PointPillars, or its DistributedDataParallel wrapper on several GPUs (then each
    process sees its own scans and the printed loss is the one of this process's scans).
    """
    model.train()
    device = anchors["anchors"].device
    sums = {"total": 0.0, "loc": 0.0, "cls": 0.0, "dir": 0.0}
    start = last = time.time()
    waiting = 0.0  # time spent waiting for the data loader (CPU), the rest is the GPU step
    for step, batch in enumerate(loader, start=1):
        waiting += time.time() - last
        labels, box_targets = compute_targets(batch, anchors, device)
        losses = pointpillars_loss(
            forward(model, batch, device), labels, box_targets, anchors["anchors"]
        )
        optimizer.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        for key in sums:
            sums[key] += losses[key].item()  # .item() waits for the GPU: the step is done
        last = time.time()
        if verbose and (step % cfg.log_every == 0 or step == len(loader)):
            seconds_per_step = (last - start) / step
            print(
                f"epoch {epoch} step {step}/{len(loader)} loss={sums['total'] / step:.3f} "
                f"(loc {sums['loc'] / step:.3f} cls {sums['cls'] / step:.3f} "
                f"dir {sums['dir'] / step:.3f}) {seconds_per_step:.2f}s/step "
                f"(data wait {waiting / step:.2f}s)",
                flush=True,
            )
    return {key: value / len(loader) for key, value in sums.items()}


@torch.no_grad()
def run_inference(
    model: PointPillars, loader: DataLoader, anchors: dict[str, torch.Tensor]
) -> list[FrameResult]:
    """Detections and ground truth of every scan of the loader, ready for kitti_ap."""
    model.eval()
    device = anchors["anchors"].device
    dataset: KittiDataset = loader.dataset
    pcfg, classes = dataset.cfg, dataset.classes
    x_min, y_min, _, x_max, y_max, _ = pcfg.point_range
    z_min, z_max = pcfg.post_center_z
    frames = []
    for batch in loader:
        detections = predict_boxes(forward(model, batch, device), anchors["anchors"])
        for frame_id, det in zip(batch["frame_id"], detections):
            labels, calib, image_size = load_annotations(dataset.root, frame_id)
            boxes = det["boxes"].cpu().numpy()
            scores = det["scores"].cpu().numpy()
            names = np.array([classes[i] for i in det["labels"].cpu().numpy()], dtype=str)
            # Authors' code: drop detections centered outside the grid, or outside the image.
            centered = (
                (boxes[:, 0] >= x_min) & (boxes[:, 0] <= x_max)
                & (boxes[:, 1] >= y_min) & (boxes[:, 1] <= y_max)
                & (boxes[:, 2] >= z_min) & (boxes[:, 2] <= z_max)
            )  # fmt: skip
            in_image, bbox_height = detections_in_image(boxes, calib, image_size)
            keep = centered & in_image
            gt = labels.names != "DontCare"
            frames.append(
                FrameResult(
                    gt_names=labels.names[gt],
                    gt_bbox_height=(labels.bbox[:, 3] - labels.bbox[:, 1])[gt],
                    gt_occluded=labels.occluded[gt],
                    gt_truncated=labels.truncated[gt],
                    gt_boxes=labels.boxes_lidar[gt],
                    dt_names=names[keep],
                    dt_bbox_height=bbox_height[keep],
                    dt_boxes=boxes[keep],
                    dt_scores=scores[keep],
                )
            )
    return frames


def evaluate(model: PointPillars, loader: DataLoader, anchors: dict[str, torch.Tensor]) -> dict:
    """KITTI AP of the model on the loader's scans."""
    frames = run_inference(model, loader, anchors)
    return kitti_ap(frames, loader.dataset.classes)


def build(cfg: TrainConfig, device: torch.device) -> tuple[PointPillars, dict]:
    """Model and anchors (on device) of a run's network."""
    pcfg = CONFIGS[cfg.network]
    anchors = {k: v.to(device) for k, v in make_anchors(pcfg).items()}
    return PointPillars(pcfg).to(device), anchors


def evaluate_checkpoint(path: Path) -> dict:
    """Val AP of a saved checkpoint (or of its overfit frames, for an overfit run)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ckpt["config"])
    device = get_device()
    model, anchors = build(cfg, device)
    model.load_state_dict(ckpt["model_state"])
    _, val_loader = make_loaders(cfg, model.cfg)
    return evaluate(model, val_loader, anchors)


def out_of_time(
    cfg: TrainConfig, session_start: float, epoch_seconds: float, device: torch.device
) -> bool:
    """Would one more epoch end after the session's time budget (cfg.max_hours)?

    On several GPUs the main process decides for all, so that they all stop after the same epoch.
    """
    elapsed = time.time() - session_start
    stop = cfg.max_hours > 0 and elapsed + epoch_seconds > cfg.max_hours * 3600
    if dist.is_initialized():
        flag = torch.tensor(int(stop), device=device)
        dist.broadcast(flag, src=0)
        stop = bool(flag.item())
    return stop


def train(cfg: TrainConfig, resume: Path | None = None) -> Path | None:
    """Full run (or resumed run), checkpoint every epoch, val AP at the end.

    Launched with torchrun on several GPUs, every process trains; only the main one (rank 0)
    prints, writes files and evaluates.
    """
    session_start = time.time()
    ckpt = None
    if resume is not None:
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        cfg = TrainConfig(**ckpt["config"])  # same run, same settings as the checkpoint
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        # Long timeout: the other GPU waits while the main one evaluates on val.
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = get_device()
    is_main = world_size == 1 or dist.get_rank() == 0
    torch.manual_seed(cfg.seed)  # same initial weights in every process
    # Every batch has the same shapes (dense P x N tensor, fixed grid): let cuDNN pick the
    # fastest convolution algorithm once. Same computation, only faster.
    torch.backends.cudnn.benchmark = True
    suffix = f"overfit{cfg.overfit}" if cfg.overfit else time.strftime("%Y%m%d-%H%M")
    cfg.run_name = cfg.run_name or f"pointpillars_{cfg.network}_{suffix}"
    run_dir = WORK_DIR / "runs" / cfg.run_name
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)

    model, anchors = build(cfg, device)  # model: the bare network, used to save and evaluate
    train_loader, val_loader = make_loaders(cfg, model.cfg, world_size)
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state"])
    net = model  # what the training steps run
    if world_size > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)  # same parameter names
        net = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_decay_epochs, gamma=cfg.lr_decay
    )
    if is_main:
        print(
            f"run={cfg.run_name} device={device} gpus={world_size} "
            f"train={len(train_loader.dataset)} scans ({len(train_loader)} steps/epoch) "
            f"val={len(val_loader.dataset)} scans",
            flush=True,
        )

    start_epoch = 1
    fields = ["epoch", "lr", "loss", "loc", "cls", "dir", "seconds"]
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        if is_main:
            print(f"resumed after epoch {ckpt['epoch']}", flush=True)
    elif is_main:
        with open(run_dir / "metrics.csv", "w", newline="") as f:
            csv.writer(f).writerow(fields)

    finished = True
    for epoch in range(start_epoch, cfg.epochs + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)  # a new shuffle every epoch
        losses = train_one_epoch(net, train_loader, optimizer, anchors, cfg, epoch, is_main)
        scheduler.step()
        if is_main:
            row = [
                epoch,
                lr,
                *(losses[k] for k in ("total", "loc", "cls", "dir")),
                time.time() - start,
            ]
            with open(run_dir / "metrics.csv", "a", newline="") as f:
                csv.writer(f).writerow(row)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "config": asdict(cfg),
                    "epoch": epoch,
                },
                run_dir / "last.pt",
            )
            print(f"epoch {epoch}/{cfg.epochs} done in {row[-1]:.0f}s, saved last.pt", flush=True)
            if cfg.eval_every and epoch % cfg.eval_every == 0 and epoch < cfg.epochs:
                print(format_ap(evaluate(model, val_loader, anchors)), flush=True)
        if world_size > 1:
            dist.barrier()  # the other GPU waits for the checkpoint (and evaluation)
        if epoch < cfg.epochs and out_of_time(cfg, session_start, time.time() - start, device):
            finished = False
            if is_main:
                print(
                    f"time budget of {cfg.max_hours} h reached: stopping after epoch {epoch}, "
                    f"continue with --resume {run_dir / 'last.pt'}",
                    flush=True,
                )
            break

    if world_size > 1:
        dist.destroy_process_group()
    if not is_main:
        return None
    if not finished:
        return run_dir  # no evaluation yet: the run continues in the next session
    frames = run_inference(model, val_loader, anchors)
    results = kitti_ap(frames, val_loader.dataset.classes)
    print(format_ap(results), flush=True)
    if cfg.overfit:  # few objects: the KITTI AP means little, plain counts are clearer
        for name in val_loader.dataset.classes:
            print(overfit_report(frames, name, model.cfg.point_range), flush=True)
    (run_dir / "val_ap.json").write_text(json.dumps(results, indent=2))
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PointPillars on KITTI.")
    for name, value in asdict(TrainConfig()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="a last.pt; its saved settings replace all options",
    )
    args = vars(parser.parse_args())
    resume = args.pop("resume")
    train(TrainConfig(**args), resume=resume)
