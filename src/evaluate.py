"""
evaluate.py
===========
Extended evaluation for burn scar segmentation models.

Loads a trained checkpoint, runs inference on the test set, and generates
structured reports: test_metrics.json, confusion_matrix.png, and
per_sample_metrics.csv.

Usage (via Makefile / Docker):
    python -m src.evaluate \
        --config configs/terratorch_burnscars.yaml \
        --manifest data/manifests/test.csv \
        --checkpoint outputs/training/checkpoints/best.ckpt \
        --output outputs/evaluation
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from terratorch.tasks import SemanticSegmentationTask

from src.utils import ensure_dir, setup_logging

log = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("configs/terratorch_burnscars.yaml")
IGNORE_INDEX = -1
NUM_CLASSES = 2
CLASS_NAMES = ["no_burn", "burned"]

# HLS normalization parameters (must match training config)
MEANS = [
    0.033349706741586841,
    0.05701185520536176,
    0.05889748132001316,
    0.2323245113436119,
    0.1972854853760658,
    0.11944914225186566,
]
STDS = [
    0.02269135568823774,
    0.026807560223070237,
    0.04004109844362779,
    0.07791732423672691,
    0.08708738838140137,
    0.07241979477437814,
]


def load_chip(path: Path) -> np.ndarray:
    """Load a GeoTIFF chip as float32 numpy array (C, H, W)."""
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)


def load_label(path: Path) -> np.ndarray:
    """Load a label mask as int64 numpy array (H, W)."""
    with rasterio.open(path) as src:
        return src.read(1).astype(np.int64)


def normalize_chip(chip: np.ndarray) -> np.ndarray:
    """Apply HLS normalization to a (C, H, W) chip."""
    means = np.array(MEANS, dtype=np.float32).reshape(-1, 1, 1)
    stds = np.array(STDS, dtype=np.float32).reshape(-1, 1, 1)
    # Replace NaN with 0 before normalization
    chip = np.nan_to_num(chip, nan=0.0)
    return (chip - means) / stds


def compute_confusion_matrix(
    pred: np.ndarray, label: np.ndarray, ignore_index: int = IGNORE_INDEX
) -> np.ndarray:
    """Compute 2x2 confusion matrix, ignoring pixels with ignore_index."""
    mask = label != ignore_index
    pred_masked = pred[mask]
    label_masked = label[mask]

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for true_cls in range(NUM_CLASSES):
        for pred_cls in range(NUM_CLASSES):
            cm[true_cls, pred_cls] = np.sum(
                (label_masked == true_cls) & (pred_masked == pred_cls)
            )
    return cm


def metrics_from_confusion_matrix(cm: np.ndarray) -> dict:
    """Compute IoU, F1, precision, recall per class from confusion matrix."""
    metrics = {}
    ious = []
    f1s = []

    for cls in range(NUM_CLASSES):
        tp = cm[cls, cls]
        fp = cm[:, cls].sum() - tp
        fn = cm[cls, :].sum() - tp

        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        name = CLASS_NAMES[cls]
        metrics[f"iou_{name}"] = round(iou, 4)
        metrics[f"precision_{name}"] = round(precision, 4)
        metrics[f"recall_{name}"] = round(recall, 4)
        metrics[f"f1_{name}"] = round(f1, 4)
        ious.append(iou)
        f1s.append(f1)

    metrics["miou"] = round(np.mean(ious), 4)
    metrics["f1_macro"] = round(np.mean(f1s), 4)
    return metrics


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Save a 2x2 confusion matrix visualization."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    # Annotate cells
    thresh = cm.max() / 2
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center", color=color, fontsize=14,
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Saved confusion matrix: %s", output_path)


def evaluate(
    checkpoint: Path,
    manifest: Path,
    output_dir: Path,
    device: str = "cuda",
) -> dict:
    """Run evaluation on the test set and generate reports.

    Args:
        checkpoint: Path to trained model checkpoint (.ckpt).
        manifest: Path to test manifest CSV.
        output_dir: Directory for output artifacts.
        device: Device for inference ('cuda' or 'cpu').

    Returns:
        Dictionary of computed metrics.
    """
    ensure_dir(output_dir)

    # Load model
    log.info("Loading checkpoint: %s", checkpoint)
    model = SemanticSegmentationTask.load_from_checkpoint(str(checkpoint))
    model.eval()
    model.to(device)

    # Read test manifest
    samples = []
    with open(manifest, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            samples.append(row)

    log.info("Evaluating %d test samples...", len(samples))

    # Accumulate confusion matrix and per-sample metrics
    total_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    per_sample_rows = []

    with torch.no_grad():
        for i, sample in enumerate(samples):
            chip_path = Path(sample["image_chip"])
            label_path = Path(sample["label_chip"])

            chip = load_chip(chip_path)
            label = load_label(label_path)

            # Normalize and convert to tensor
            chip_norm = normalize_chip(chip)
            chip_tensor = torch.from_numpy(chip_norm).unsqueeze(0).to(device)

            # Forward pass
            output = model(chip_tensor)
            # Handle ModelOutput or raw tensor
            if hasattr(output, "output"):
                logits = output.output
            else:
                logits = output
            pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()

            # Confusion matrix for this sample
            cm = compute_confusion_matrix(pred, label)
            total_cm += cm

            # Per-sample metrics
            sample_metrics = metrics_from_confusion_matrix(cm)
            mask = label != IGNORE_INDEX
            burn_pixels = int(np.sum(label[mask] == 1))

            per_sample_rows.append({
                "chip_name": chip_path.stem,
                "scene_id": sample.get("scene_id", ""),
                "iou_burned": sample_metrics["iou_burned"],
                "f1_burned": sample_metrics["f1_burned"],
                "burn_area_px": burn_pixels,
            })

            if (i + 1) % 20 == 0:
                log.info("  Processed %d / %d samples", i + 1, len(samples))

    # Compute overall metrics
    metrics = metrics_from_confusion_matrix(total_cm)
    log.info("Test metrics: %s", metrics)

    # Write test_metrics.json
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint": checkpoint.name,
        "num_samples": len(samples),
        "metrics": metrics,
        "confusion_matrix": total_cm.tolist(),
    }
    json_path = output_dir / "test_metrics.json"
    json_path.write_text(json.dumps(report, indent=2))
    log.info("Saved metrics: %s", json_path)

    # Write confusion_matrix.png
    plot_confusion_matrix(total_cm, output_dir / "confusion_matrix.png")

    # Write per_sample_metrics.csv
    csv_path = output_dir / "per_sample_metrics.csv"
    fieldnames = [
        "chip_name", "scene_id", "iou_burned", "f1_burned", "burn_area_px",
    ]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_sample_rows)
    log.info("Saved per-sample metrics: %s", csv_path)

    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate burn scar model and generate reports",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="TerraTorch YAML config (default: %(default)s)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained model checkpoint (.ckpt)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/test.csv"),
        help="Path to test manifest CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/evaluation"),
        help="Output directory for reports (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for inference (default: cuda)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    if not args.checkpoint.exists():
        log.error("Checkpoint not found: %s", args.checkpoint)
        return 1

    if not args.manifest.exists():
        log.error("Manifest not found: %s", args.manifest)
        return 1

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    evaluate(
        checkpoint=args.checkpoint,
        manifest=args.manifest,
        output_dir=args.output,
        device=device,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
