"""Inference and classification metrics for a trained PointNet."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, num_classes: int) -> dict[str, float]:
    """Run the model on a loader of (B, N, 3) clouds; return loss, overall and mean class accuracy."""
    model.eval()  # BatchNorm uses running stats, dropout is off
    device = next(model.parameters()).device
    total_loss, correct = 0.0, 0
    per_class_correct = torch.zeros(num_classes)
    per_class_total = torch.zeros(num_classes)
    for points, labels in loader:
        points, labels = points.to(device), labels.to(device)
        logits, _ = model(points)  # (B, num_classes)
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        hits = (logits.argmax(dim=1) == labels).cpu()  # (B,) True where prediction is right
        correct += hits.sum().item()
        labels = labels.cpu()
        per_class_total += torch.bincount(labels, minlength=num_classes)
        per_class_correct += torch.bincount(labels[hits], minlength=num_classes)
    n = int(per_class_total.sum())
    present = per_class_total > 0  # ignore classes absent from this loader
    return {
        "loss": total_loss / n,
        "acc": correct / n,
        "mean_class_acc": (per_class_correct[present] / per_class_total[present]).mean().item(),
    }
