"""
evaluate_golden_survey.py
==========================
Evaluation script for golden survey datasets using AOI shapefiles as ground truth.

This script:
1. Rasterizes AOI shapefile polygons to create ground truth masks
2. Loads prediction rasters (*_pred.tif)
3. Computes metrics (IoU, precision, recall, F1) comparing predictions to ground truth
4. Generates evaluation reports (JSON, CSV, confusion matrix plot)

Usage (via Makefile / Docker):
    python -m src.evaluate_golden_survey \
        --predictions-dir outputs/predictions \
        --golden-dir data/golden-survey-datasets \
        --output-dir outputs/evaluation_golden_survey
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
from rasterio import features
from tqdm import tqdm

from src.utils import ensure_dir, setup_logging

log = logging.getLogger(__name__)

# Evaluation constants
NUM_CLASSES = 2
CLASS_NAMES = ["no_burn", "burned"]
BURN_VALUE = 1
NO_BURN_VALUE = 0
NODATA_VALUE = 255


def find_matching_samples(
    predictions_dir: Path,
    golden_dir: Path,
) -> list[dict]:
    """Find matching prediction and ground truth pairs.

    Args:
        predictions_dir: Directory containing prediction subdirectories
        golden_dir: Directory containing golden survey datasets

    Returns:
        List of dicts with prediction_path, shapefile_path, scene_id
    """
    samples = []
    pred_dirs = [d for d in predictions_dir.iterdir() if d.is_dir()]

    for pred_dir in pred_dirs:
        # Parse directory name: location_pre_date_post_date_target_date
        dir_name = pred_dir.name
        # Find prediction file
        pred_files = list(pred_dir.glob("*_pred.tif"))
        if not pred_files:
            log.warning("No prediction file found in %s", pred_dir)
            continue
        if len(pred_files) > 1:
            log.warning("Multiple prediction files in %s, using first", pred_dir)

        pred_path = pred_files[0]

        # Try to find matching golden survey directory
        # Directory name format: location_pre_date_post_date
        parts = dir_name.split("_")
        if len(parts) >= 3:
            # Extract location and dates
            # Try different combinations
            golden_subdirs = [
                golden_dir / f"{parts[0]}_{parts[1]}_{parts[2]}",  # location_pre_post
            ]

            # Also try with just location and pre_date if needed
            for i in range(3, min(6, len(parts) + 1)):
                golden_subdirs.append(golden_dir / "_".join(parts[:i]))

            golden_path = None
            for subdir in golden_subdirs:
                if subdir.exists() and (subdir / "label").exists():
                    golden_path = subdir
                    break

            if golden_path is None:
                log.warning("No matching golden survey directory for %s", dir_name)
                continue

            # Find shapefile
            shp_files = list((golden_path / "label").glob("*.shp"))
            if not shp_files:
                log.warning("No shapefile found in %s/label", golden_path)
                continue
            shp_path = shp_files[0]

            samples.append({
                "prediction_path": pred_path,
                "shapefile_path": shp_path,
                "scene_id": dir_name,
                "golden_path": golden_path,
            })
            log.info("Found match: %s -> %s", dir_name, golden_path.name)

    log.info("Found %d matching prediction/ground truth pairs", len(samples))
    return samples


def rasterize_shapefile(
    shapefile_path: Path,
    reference_raster_path: Path,
    burn_field: str = "burn",
) -> np.ndarray:
    """Rasterize shapefile polygons to match reference raster dimensions.

    Args:
        shapefile_path: Path to shapefile with burn polygons
        reference_raster_path: Path to reference raster for dimensions
        burn_field: Field name to determine burn class (default: "burn")

    Returns:
        Rasterized mask as numpy array with values 0 (no burn) or 1 (burn)
    """
    import geopandas as gpd

    # Read reference raster for dimensions
    with rasterio.open(reference_raster_path) as src:
        shape = (src.height, src.width)
        transform = src.transform
        crs = src.crs

    # Read shapefile
    gdf = gpd.read_file(shapefile_path)

    # Reproject to match raster CRS if needed
    if gdf.crs != crs:
        gdf = gdf.to_crs(crs)

    # Create empty mask
    mask = np.zeros(shape, dtype=np.uint8)

    # Get burn polygons
    # Check for burn field and filter for burned features
    if burn_field in gdf.columns:
        # Filter for burn polygons (assuming "yes" or similar values indicate burn)
        burn_values = ["yes", "Yes", "YES", "burn", "Burn", "BURN", "1", 1, True]
        burn_gdf = gdf[gdf[burn_field].isin(burn_values)]
    else:
        # If no burn field, use all polygons
        log.warning("Burn field '%s' not found, using all polygons", burn_field)
        burn_gdf = gdf

    if burn_gdf.empty:
        log.warning("No burn polygons found in shapefile")
        return mask

    # Rasterize polygons
    shapes = ((geom, BURN_VALUE) for geom in burn_gdf.geometry)
    burned = features.rasterize(
        shapes,
        out_shape=shape,
        transform=transform,
        fill=NO_BURN_VALUE,
        dtype=np.uint8,
    )

    return burned


def compute_confusion_matrix(
    pred: np.ndarray,
    label: np.ndarray,
) -> np.ndarray:
    """Compute 2x2 confusion matrix.

    Args:
        pred: Prediction array with values 0 (no burn) or 1 (burn)
        label: Ground truth array with values 0 (no burn) or 1 (burn)

    Returns:
        2x2 confusion matrix as numpy array
    """
    # Flatten arrays
    pred_flat = pred.ravel()
    label_flat = label.ravel()

    # Filter out no-data values
    valid_mask = pred_flat != NODATA_VALUE

    pred_flat = pred_flat[valid_mask]
    label_flat = label_flat[valid_mask]

    # Compute confusion matrix
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for true_cls in range(NUM_CLASSES):
        for pred_cls in range(NUM_CLASSES):
            cm[true_cls, pred_cls] = np.sum(
                (label_flat == true_cls) & (pred_flat == pred_cls)
            )

    return cm


def metrics_from_confusion_matrix(cm: np.ndarray) -> dict:
    """Compute IoU, F1, precision, recall per class from confusion matrix.

    Args:
        cm: 2x2 confusion matrix

    Returns:
        Dictionary with metrics for each class
    """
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
    """Save a 2x2 confusion matrix visualization.

    Args:
        cm: 2x2 confusion matrix
        output_path: Path to save the plot
    """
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


def plot_sample_metrics(
    per_sample_rows: list[dict],
    output_path: Path,
) -> None:
    """Create per-sample metrics visualization.

    Args:
        per_sample_rows: List of per-sample metric dictionaries
        output_path: Path to save the plot
    """
    if not per_sample_rows:
        log.warning("No samples to plot")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Extract data
    scenes = [r["scene_id"] for r in per_sample_rows]
    iou_burned = [r["iou_burned"] for r in per_sample_rows]
    f1_burned = [r["f1_burned"] for r in per_sample_rows]

    # Sort by IoU for better visualization
    sorted_indices = np.argsort(iou_burned)
    scenes_sorted = [scenes[i] for i in sorted_indices]
    iou_burned_sorted = [iou_burned[i] for i in sorted_indices]
    f1_burned_sorted = [f1_burned[i] for i in sorted_indices]

    x_pos = np.arange(len(scenes))

    # IoU bar chart
    ax = axes[0, 0]
    bars = ax.barh(x_pos, iou_burned_sorted, color="steelblue")
    ax.set_yticks(x_pos)
    ax.set_yticklabels([s[:20] + "..." if len(s) > 20 else s for s in scenes_sorted],
                       fontsize=8)
    ax.set_xlabel("IoU (Burned)")
    ax.set_title("IoU per Scene (Burned Class)")
    ax.set_xlim(0, 1)

    # F1 bar chart
    ax = axes[0, 1]
    bars = ax.barh(x_pos, f1_burned_sorted, color="forestgreen")
    ax.set_yticks(x_pos)
    ax.set_yticklabels([s[:20] + "..." if len(s) > 20 else s for s in scenes_sorted],
                       fontsize=8)
    ax.set_xlabel("F1 Score (Burned)")
    ax.set_title("F1 Score per Scene (Burned Class)")
    ax.set_xlim(0, 1)

    # Histogram of IoU
    ax = axes[1, 0]
    ax.hist(iou_burned, bins=20, color="steelblue", edgecolor="black", alpha=0.7)
    ax.set_xlabel("IoU (Burned)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of IoU (Burned Class)")
    ax.axvline(np.mean(iou_burned), color="red", linestyle="--",
               label=f"Mean: {np.mean(iou_burned):.3f}")
    ax.legend()

    # Scatter plot: IoU vs F1
    ax = axes[1, 1]
    ax.scatter(iou_burned, f1_burned, alpha=0.6, s=100)
    ax.set_xlabel("IoU (Burned)")
    ax.set_ylabel("F1 Score (Burned)")
    ax.set_title("IoU vs F1 Score")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Saved sample metrics plot: %s", output_path)


def evaluate(
    samples: list[dict],
    output_dir: Path,
    burn_field: str = "burn",
) -> dict:
    """Run evaluation on golden survey datasets and generate reports.

    Args:
        samples: List of dicts with prediction_path, shapefile_path, scene_id
        output_dir: Directory for output artifacts
        burn_field: Field name in shapefile for burn class

    Returns:
        Dictionary of computed metrics
    """
    ensure_dir(output_dir)

    log.info("Evaluating %d samples...", len(samples))

    # Accumulate confusion matrix and per-sample metrics
    total_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    per_sample_rows = []

    for sample in tqdm(samples, desc="Processing samples"):
        pred_path = sample["prediction_path"]
        shp_path = sample["shapefile_path"]
        scene_id = sample["scene_id"]

        try:
            # Load prediction
            with rasterio.open(pred_path) as src:
                pred = src.read(1)

            # Rasterize shapefile to create ground truth
            label = rasterize_shapefile(shp_path, pred_path, burn_field)

            # Ensure arrays have same shape
            if pred.shape != label.shape:
                log.warning(
                    "Shape mismatch for %s: pred %s vs label %s. Resizing label.",
                    scene_id, pred.shape, label.shape
                )
                # Resize label to match prediction
                from scipy.ndimage import zoom
                scale_factors = (
                    pred.shape[0] / label.shape[0],
                    pred.shape[1] / label.shape[1],
                )
                label = zoom(label, scale_factors, order=0)

            # Compute confusion matrix
            cm = compute_confusion_matrix(pred, label)
            total_cm += cm

            # Per-sample metrics
            sample_metrics = metrics_from_confusion_matrix(cm)
            valid_mask = pred != NODATA_VALUE
            burn_pixels = int(np.sum(label[valid_mask == 1] == BURN_VALUE))
            total_pixels = int(np.sum(valid_mask))

            per_sample_rows.append({
                "scene_id": scene_id,
                "iou_burned": sample_metrics["iou_burned"],
                "f1_burned": sample_metrics["f1_burned"],
                "precision_burned": sample_metrics["precision_burned"],
                "recall_burned": sample_metrics["recall_burned"],
                "burn_area_px": burn_pixels,
                "total_valid_px": total_pixels,
            })

            log.info("  %s: IoU=%.3f, F1=%.3f", scene_id,
                     sample_metrics["iou_burned"], sample_metrics["f1_burned"])

        except Exception as e:
            log.error("Error processing %s: %s", scene_id, e)
            continue

    if not per_sample_rows:
        log.error("No samples were successfully processed")
        return {}

    # Compute overall metrics
    metrics = metrics_from_confusion_matrix(total_cm)
    log.info("Overall metrics: %s", metrics)

    # Write test_metrics.json
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "num_samples": len(per_sample_rows),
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
        "scene_id", "iou_burned", "f1_burned", "precision_burned",
        "recall_burned", "burn_area_px", "total_valid_px",
    ]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_sample_rows)
    log.info("Saved per-sample metrics: %s", csv_path)

    # Write sample metrics visualization
    plot_sample_metrics(per_sample_rows, output_dir / "sample_metrics.png")

    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate golden survey datasets using shapefile ground truth",
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("outputs/predictions"),
        help="Directory containing prediction subdirectories (default: %(default)s)",
    )
    parser.add_argument(
        "--golden-dir",
        type=Path,
        default=Path("data/golden-survey-datasets"),
        help="Directory containing golden survey datasets (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/evaluation_golden_survey"),
        help="Output directory for reports (default: %(default)s)",
    )
    parser.add_argument(
        "--burn-field",
        type=str,
        default="burn",
        help="Field name in shapefile for burn class (default: %(default)s)",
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

    if not args.predictions_dir.exists():
        log.error("Predictions directory not found: %s", args.predictions_dir)
        return 1

    if not args.golden_dir.exists():
        log.error("Golden survey directory not found: %s", args.golden_dir)
        return 1

    # Find matching samples
    samples = find_matching_samples(args.predictions_dir, args.golden_dir)

    if not samples:
        log.error("No matching prediction/ground truth pairs found")
        return 1

    # Run evaluation
    metrics = evaluate(samples, args.output_dir, args.burn_field)

    if not metrics:
        return 1

    # Print summary
    log.info("=" * 60)
    log.info("EVALUATION SUMMARY")
    log.info("=" * 60)
    log.info("Number of scenes: %d", len(samples))
    log.info("Mean IoU (burned): %.4f", metrics["iou_burned"])
    log.info("Mean F1 (burned): %.4f", metrics["f1_burned"])
    log.info("Precision (burned): %.4f", metrics["precision_burned"])
    log.info("Recall (burned): %.4f", metrics["recall_burned"])
    log.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
