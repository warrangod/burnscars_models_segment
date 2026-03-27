"""
predict_from_bands.py
======================
Prediction script for pre-separated Sentinel-2 band files.

This script reads separate band files (b2, b3, b4, b8, b11, b12), stacks them
in the correct order for Prithvi model, and performs chip-by-chip inference
without writing intermediate chip files to disk.

TEMPORARY NOTE: This version uses B08 instead of B8A for compatibility with
version_12 model. Revert to B8A for future models.

Key features:
- Memory-efficient: processes chip-by-chip, doesn't write intermediate files
- Supports 256x256 chips (configurable)
- Automatic band file discovery (supports various naming patterns)
- Overlap averaging for smooth mosaicking
- Preserves geospatial metadata

Usage (via Makefile / Docker):
    python -m src.predict_from_bands \
        --bands-dir /fs6/sugarcane_burn_scars/demo-v2/processing/KHON_KAEN/2026-02-04 \
        --checkpoint outputs/training/logs/version_11/checkpoints/burnscars-epoch=60-val_loss=0.0000.ckpt \
        --output outputs/predictions/KHON_KAEN_2026-02-04
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.transform import Affine
import torch
from terratorch.tasks import SemanticSegmentationTask

from src.utils import ensure_dir, setup_logging

logger = logging.getLogger(__name__)

# Band mapping: Sentinel-2 band name to Prithvi input order
# TEMPORARY: Using B08 instead of B8A for version_12 model compatibility
BAND_ORDER = {
    "b2": 0,   # Blue
    "b3": 1,   # Green
    "b4": 2,   # Red
    "b8": 3,   # NIR (B08 - TEMPORARY for version_12 model, normally B8A)
    "b11": 4,  # SWIR 1
    "b12": 5,  # SWIR 2
}

# Common band file naming patterns
BAND_PATTERNS = [
    "b{band}_{area}_{date}.tif",      # b2_KHON_KAEN_2026-02-04.tif
    "b{band}_{area}_{date}.tif",      # B11_KHON_KAEN_2026-02-04.tif
    "{band}_{area}_{date}.tif",       # 2_KHON_KAEN_2026-02-04.tif
    "B0{band}_{area}_{date}.tif",     # B02_KHON_KAEN_2026-02-04.tif
    "B{band}_{area}_{date}.tif",      # B11_KHON_KAEN_2026-02-04.tif
    "{area}_B{band}.tif",             # KHON_KAEN_B02.tif
    "S2_{band}.tif",                  # S2_B02.tif
]

# HLS normalization (must match training config)
MEANS = np.array([
    0.033349706741586841,
    0.05701185520536176,
    0.05889748132001316,
    0.2323245113436119,
    0.1972854853760658,
    0.11944914225186566,
], dtype=np.float32).reshape(-1, 1, 1)

STDS = np.array([
    0.02269135568823774,
    0.026807560223070237,
    0.04004109844362779,
    0.07791732423672691,
    0.08708738838140137,
    0.07241979477437814,
], dtype=np.float32).reshape(-1, 1, 1)


def find_band_files(bands_dir: Path, area: str, date: str) -> tuple[dict[str, Path], str]:
    """Find all 6 required band files in the directory and extract common prefix.

    Args:
        bands_dir: Directory containing band files
        area: Area name (e.g., "KHON_KAEN")
        date: Date string (e.g., "2026-02-04")

    Returns:
        (band_files_dict, prefix) - Dictionary mapping band number to file paths,
        and the common prefix extracted from filenames
    """
    bands_dir = Path(bands_dir)
    band_files = {}

    # List all .tif files in directory
    tif_files = list(bands_dir.glob("*.tif")) + list(bands_dir.glob("*.tiff"))

    # Try to match band files
    # TEMPORARY: Using "8" instead of "8a" for version_12 model compatibility
    for band_num in ["2", "3", "4", "8", "11", "12"]:
        found = False

        # Pattern 1: b{band}_{area}_{date}.tif (e.g., b2_KHON_KAEN_2026-02-04.tif)
        for f in tif_files:
            stem = f.stem.lower()
            if f"b{band_num}_" in stem or f"_b{band_num}." in stem:
                band_files[f"b{band_num}"] = f
                found = True
                break

        # Pattern 2: B0{band} or B{band} (e.g., B02, B11)
        # B08 is used instead of B8A for version_12 model
        if not found:
            if band_num == "8":
                band_prefix = "B08"  # B08 for version_12 model
            elif band_num in ["2", "3", "4"]:
                band_prefix = f"B0{band_num}"
            else:
                band_prefix = f"B{band_num.upper()}"
            for f in tif_files:
                if band_prefix in f.stem.upper():
                    band_files[f"b{band_num}"] = f
                    found = True
                    break

        if not found:
            band_display = "B08" if band_num == "8" else f"B0{band_num}" if band_num in ["2", "3", "4"] else f"B{band_num.upper()}"
            raise FileNotFoundError(
                f"Could not find band file for {band_display} in {bands_dir}. "
                f"Available files: {[f.name for f in tif_files]}"
            )

    logger.info("Found band files:")
    for band_key in ["b2", "b3", "b4", "b8", "b11", "b12"]:
        logger.info("  %s: %s", band_key.upper(), band_files[band_key].name)

    # Extract common prefix from band filenames
    # Use b4 (Red) as reference since it's commonly present
    ref_file = band_files["b4"].stem

    # Remove band prefix to get the common suffix
    # Try patterns like "b4_", "B04_", "B4_"
    prefix = ref_file
    for pattern in ["b4_", "b04_", "B04_", "B4_", "4_"]:
        if prefix.lower().startswith(pattern):
            prefix = prefix[len(pattern):]
            break

    # If no pattern matched, use the directory name as fallback
    if prefix == ref_file:
        prefix = bands_dir.name

    logger.info("Extracted prefix from band files: %s", prefix)

    return band_files, prefix

def validate_band_files(band_files: dict[str, Path]) -> Tuple[int, int, Affine, str]:
    """Validate that all band files have matching dimensions and metadata.

    Returns:
        (height, width, transform, crs)
    """
    ref_path = band_files["b2"]
    profiles = {}

    for band_key, path in band_files.items():
        with rasterio.open(path) as src:
            profiles[band_key] = {
                "shape": (src.height, src.width),
                "transform": src.transform,
                "crs": src.crs,
                "dtype": src.dtypes[0],
            }

    # Check all bands have matching shape
    ref_shape = profiles["b2"]["shape"]
    ref_transform = profiles["b2"]["transform"]
    ref_crs = profiles["b2"]["crs"]

    for band_key, profile in profiles.items():
        if profile["shape"] != ref_shape:
            raise ValueError(
                f"Band {band_key} has different shape: "
                f"{profile['shape']} vs {ref_shape}"
            )
        if profile["crs"] != ref_crs:
            logger.warning(
                f"Band {band_key} has different CRS: {profile['crs']} vs {ref_crs}"
            )

    return ref_shape[0], ref_shape[1], ref_transform, str(ref_crs)


def generate_windows(
    height: int,
    width: int,
    chip_size: int = 256,
    overlap: int = 128,
) -> List[Tuple[int, int, int, int, int, int]]:
    """Generate sliding window positions for chipping.

    Returns:
        List of (row_idx, col_idx, row_off, col_off, row_end, col_end)
    """
    windows = []
    stride = chip_size - overlap

    row_idx = 0
    for row_off in range(0, height, stride):
        col_idx = 0
        for col_off in range(0, width, stride):
            row_end = min(row_off + chip_size, height)
            col_end = min(col_off + chip_size, width)

            # Skip if window is too small
            if (row_end - row_off) < chip_size // 2 or (col_end - col_off) < chip_size // 2:
                continue

            windows.append((row_idx, col_idx, row_off, col_off, row_end, col_end))
            col_idx += 1
        row_idx += 1

    return windows


def read_chip_from_bands(
    band_files: dict[str, Path],
    row_off: int,
    col_off: int,
    row_end: int,
    col_end: int,
) -> np.ndarray:
    """Read a chip from all bands and stack them.

    Returns:
        (6, H, W) array with bands in correct order for Prithvi
    """
    chip_data = np.zeros((6, row_end - row_off, col_end - col_off), dtype=np.float32)

    window = rasterio.windows.Window(col_off, row_off, col_end - col_off, row_end - row_off)

    for band_key, path in band_files.items():
        band_idx = BAND_ORDER[band_key]
        with rasterio.open(path) as src:
            data = src.read(1, window=window)
            chip_data[band_idx] = data.astype(np.float32)

    return chip_data


def normalize_chip(chip: np.ndarray) -> np.ndarray:
    """Apply HLS normalization to chip data."""
    chip = np.nan_to_num(chip, nan=0.0)
    return (chip - MEANS) / STDS


def run_inference_on_bands(
    band_files: dict[str, Path],
    checkpoint: Path,
    output_dir: Path,
    chip_size: int = 256,
    overlap: int = 128,
    threshold: float = 0.5,
    device: str = "cuda",
    batch_size: int = 8,
) -> Tuple[Path, Path, dict]:
    """Run chip-by-chip inference on stacked bands.

    Returns:
        (pred_path, prob_path, metadata)
    """
    ensure_dir(output_dir)
    t0 = time.time()

    # Validate band files
    logger.info("Validating band files...")
    height, width, ref_transform, crs = validate_band_files(band_files)

    # Generate windows
    logger.info("Generating windows (chip_size=%d, overlap=%d)...", chip_size, overlap)
    windows = generate_windows(height, width, chip_size, overlap)
    logger.info("Created %d windows", len(windows))

    # Load model
    logger.info("Loading checkpoint: %s", checkpoint)
    model = SemanticSegmentationTask.load_from_checkpoint(str(checkpoint))
    model.eval()
    model.to(device)

    # CUDA optimizations for faster inference
    if device == "cuda":
        torch.backends.cudnn.benchmark = True  # Faster for fixed input sizes
        torch.backends.cuda.matmul.allow_tf32 = True

    # Allocate accumulation arrays
    prob_sum = np.zeros((height, width), dtype=np.float64)
    count = np.zeros((height, width), dtype=np.int32)

    # Process windows
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch_windows = windows[i : i + batch_size]
            batch_chips = []
            batch_offsets = []
            batch_orig_shapes = []

            for row_idx, col_idx, row_off, col_off, row_end, col_end in batch_windows:
                chip = read_chip_from_bands(band_files, row_off, col_off, row_end, col_end)
                orig_h, orig_w = chip.shape[1], chip.shape[2]

                # Pad chip to chip_size with nodata (0)
                if orig_h < chip_size or orig_w < chip_size:
                    padded_chip = np.zeros((6, chip_size, chip_size), dtype=np.float32)
                    padded_chip[:, :orig_h, :orig_w] = chip
                    chip = padded_chip

                chip_norm = normalize_chip(chip)
                batch_chips.append(chip_norm)
                batch_offsets.append((row_off, col_off, row_end, col_end))
                batch_orig_shapes.append((orig_h, orig_w))

            # Stack and convert to tensor
            batch_tensor = torch.from_numpy(np.stack(batch_chips, axis=0)).to(device)

            # Inference
            output = model(batch_tensor)
            if hasattr(output, "output"):
                logits = output.output
            else:
                logits = output

            # Softmax -> burn probability
            probs = torch.softmax(logits, dim=1)[:, 1, :, :]
            probs_np = probs.cpu().numpy()

            # Accumulate (trim padded regions)
            for (row_off, col_off, row_end, col_end), (orig_h, orig_w), prob in zip(
                batch_offsets, batch_orig_shapes, probs_np
            ):
                # Only use the valid (non-padded) region
                prob_valid = prob[:orig_h, :orig_w]
                prob_sum[row_off:row_off+orig_h, col_off:col_off+orig_w] += prob_valid
                count[row_off:row_off+orig_h, col_off:col_off+orig_w] += 1

            if (i + batch_size) % (batch_size * 10) == 0 or i == 0:
                logger.info("  Processed %d / %d windows", min(i + batch_size, len(windows)), len(windows))

    # Compute mean probability
    with np.errstate(divide="ignore", invalid="ignore"):
        prob_map = np.where(count > 0, prob_sum / count, np.nan).astype(np.float32)

    # Binary mask
    pred_mask = np.where(count > 0, (prob_map >= threshold).astype(np.uint8), 255)

    # Write probability map
    prob_path = output_dir / "prediction_prob.tif"
    prob_profile = {
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": ref_transform,
        "nodata": np.nan,
        "compress": "lzw",
        "predictor": 3,
    }
    with rasterio.open(prob_path, "w", **prob_profile) as dst:
        dst.write(prob_map[np.newaxis, :, :])
    logger.info("Wrote probability map: %s", prob_path)

    # Write prediction mask
    pred_path = output_dir / "prediction_mask.tif"
    pred_profile = {
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": ref_transform,
        "nodata": 255,
        "compress": "lzw",
        "predictor": 2,
    }
    with rasterio.open(pred_path, "w", **pred_profile) as dst:
        dst.write(pred_mask[np.newaxis, :, :])
    logger.info("Wrote prediction mask: %s", pred_path)

    # Compute stats
    valid_mask = pred_mask != 255
    total_valid = int(np.sum(valid_mask))
    total_burn = int(np.sum(pred_mask[valid_mask] == 1))
    pixel_res = abs(ref_transform.a)
    burn_area_ha = round(total_burn * (pixel_res ** 2) / 10000, 2)

    elapsed = round(time.time() - t0, 1)

    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint": checkpoint.name,
        "chip_size": chip_size,
        "overlap": overlap,
        "threshold": threshold,
        "num_windows": len(windows),
        "raster_shape": [height, width],
        "crs": crs,
        "pixel_resolution_m": pixel_res,
        "total_valid_pixels": total_valid,
        "total_burn_pixels": total_burn,
        "burn_area_ha": burn_area_ha,
        "processing_time_sec": elapsed,
        "outputs": {
            "pred": str(pred_path),
            "prob": str(prob_path),
        },
    }

    return pred_path, prob_path, metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict burn scars from separate Sentinel-2 band files",
    )
    parser.add_argument(
        "--bands-dir", type=Path, required=True,
        help="Directory containing separate band files (b2, b3, b4, b8, b11, b12)",
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True,
        help="Path to trained model checkpoint (.ckpt)",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output directory for predictions",
    )
    parser.add_argument(
        "--chip-size", type=int, default=256,
        help="Chip size in pixels (default: 256)",
    )
    parser.add_argument(
        "--overlap", type=int, default=128,
        help="Overlap between chips in pixels (default: 128)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Burn probability threshold (default: 0.5)",
    )
    parser.add_argument(
        "--device", default="cuda", choices=["cuda", "cpu"],
        help="Device for inference (default: cuda)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Inference batch size (default: 8)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    if not args.checkpoint.exists():
        logger.error("Checkpoint not found: %s", args.checkpoint)
        return 1

    if not args.bands_dir.exists():
        logger.error("Bands directory not found: %s", args.bands_dir)
        return 1

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    logger.info("=" * 60)
    logger.info("Band-based Prediction Pipeline")
    logger.info("  Bands dir: %s", args.bands_dir)
    logger.info("  Checkpoint: %s", args.checkpoint)
    logger.info("  Output: %s", args.output)
    logger.info("  Chip size: %d, Overlap: %d", args.chip_size, args.overlap)
    logger.info("=" * 60)

    try:
        # Find band files and extract prefix
        band_files, prefix = find_band_files(args.bands_dir, "", "")

        # Create output directory with prefix
        output_dir = args.output / prefix
        logger.info("Output directory: %s", output_dir)

        # Run inference
        pred_path, prob_path, metadata = run_inference_on_bands(
            band_files=band_files,
            checkpoint=args.checkpoint,
            output_dir=output_dir,
            chip_size=args.chip_size,
            overlap=args.overlap,
            threshold=args.threshold,
            device=device,
            batch_size=args.batch_size,
        )

        # Write metadata
        meta_path = output_dir / "metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2))
        logger.info("Wrote metadata: %s", meta_path)

        logger.info("=" * 60)
        logger.info("DONE in %.1f sec", metadata["processing_time_sec"])
        logger.info("  Burn pixels: %d (%.2f ha)", metadata["total_burn_pixels"], metadata["burn_area_ha"])
        logger.info("  Pred: %s", pred_path)
        logger.info("  Prob: %s", prob_path)
        logger.info("=" * 60)

        return 0

    except Exception as e:
        logger.exception("Prediction failed: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
