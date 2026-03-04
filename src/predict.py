"""
predict.py
==========
End-to-end prediction pipeline: AOI + date → Sentinel-2 retrieval →
6-band extraction → 512x512 chipping → model inference → mosaic → output.

Reuses existing modules for data preprocessing, tiling, and normalization
to ensure identical input preparation as training.

Usage (via Makefile / Docker):
    python -m src.predict \
        --aoi path/to/aoi.shp \
        --date 2026-02-04 \
        --checkpoint outputs/training/checkpoints/best.ckpt \
        --output outputs/predictions
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry import box
from terratorch.tasks import SemanticSegmentationTask

# Add src/ to sys.path so that dataset_preparation.py's bare imports
# (e.g. "from data_preprocessing import ...") resolve correctly when
# this module is loaded as part of the src package (python -m src.predict).
_src_dir = str(Path(__file__).resolve().parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from src.data_preprocessing import (
    Sentinel2ToPrithviConverter,
    SceneInfo,
    get_tiles_from_aoi,
    retrieve_all_safe_candidates,
)
from src.dataset_preparation import (
    _ensure_same_crs,
    _is_all_nodata,
    _merge_cloud_masks,
    _merge_rasters,
)
from src.evaluate import MEANS, STDS, normalize_chip
from src.tiling import ImageTiler, _generate_windows
from src.utils import ensure_dir, setup_logging

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# 1. AOI loading
# ──────────────────────────────────────────────────────────────────────

def load_aoi(aoi_path: Path) -> gpd.GeoDataFrame:
    """Read AOI geometry from shapefile, GeoPackage, or GeoJSON.

    Returns a GeoDataFrame reprojected to EPSG:4326.
    """
    aoi_path = Path(aoi_path)
    if not aoi_path.exists():
        raise FileNotFoundError(f"AOI file not found: {aoi_path}")

    layer = "polygons" if aoi_path.suffix.lower() == ".gpkg" else None
    if layer:
        try:
            gdf = gpd.read_file(str(aoi_path), layer=layer)
        except Exception:
            gdf = gpd.read_file(str(aoi_path))
    else:
        gdf = gpd.read_file(str(aoi_path))

    if gdf.empty:
        raise ValueError(f"AOI file is empty: {aoi_path}")

    if gdf.crs is None:
        gdf.set_crs(epsg=4326, inplace=True)
    else:
        gdf = gdf.to_crs(epsg=4326)

    logger.info(
        "Loaded AOI: %s (%d features, bounds=%.4f,%.4f,%.4f,%.4f)",
        aoi_path.name, len(gdf), *gdf.total_bounds,
    )
    return gdf


# ──────────────────────────────────────────────────────────────────────
# 2. Sentinel-2 extraction (6-band + cloud mask)
# ──────────────────────────────────────────────────────────────────────

def extract_scene(
    aoi_gdf: gpd.GeoDataFrame,
    target_date: date,
    run_dir: Path,
    date_tolerance: int = 1,
    overwrite: bool = False,
) -> Tuple[Optional[Path], Optional[Path], List[str], List[str]]:
    """Discover MGRS tiles, extract 6-band + cloud mask, merge if multi-tile.

    Returns:
        (merged_image_path, merged_cloud_path, tile_ids, safe_names)
        or (None, None, [], []) if no usable data found.
    """
    processed_dir = ensure_dir(run_dir / "processed")
    converter = Sentinel2ToPrithviConverter(output_dir=processed_dir)

    # Build a dummy SceneInfo for the converter API
    scene = SceneInfo(
        scene_id="predict",
        category="prediction",
        pre_tci=Path(""),
        post_tci=Path(""),
        label_path=Path(""),
        post_date=target_date,
        aoi_bounds=tuple(aoi_gdf.total_bounds),
        is_aoi_crop=False,
    )

    tiles = get_tiles_from_aoi(aoi_gdf)
    if not tiles:
        logger.error("No MGRS tiles found for AOI")
        return None, None, [], []

    logger.info("MGRS tiles intersecting AOI: %s", tiles)

    # Write AOI as a temporary shapefile for clip_to_label_extent
    aoi_shp = processed_dir / "aoi_clip.shp"
    if not aoi_shp.exists() or overwrite:
        aoi_gdf.to_file(str(aoi_shp))

    valid_images: List[Path] = []
    valid_clouds: List[Path] = []
    valid_tile_ids: List[str] = []
    safe_names: List[str] = []

    for tile_id in tiles:
        logger.info("Retrieving Sentinel-2 data for tile %s ...", tile_id)
        candidates = retrieve_all_safe_candidates(
            tile_id, target_date, date_tolerance_days=date_tolerance,
        )
        if not candidates:
            logger.warning("No SAFE for tile %s — skipping", tile_id)
            continue

        # Use best candidate only (avoid duplicates for prediction)
        best = candidates[0]
        safe_names.append(best.path.name)

        try:
            image_path = converter.extract_6bands(
                best.path, scene, tile_id=tile_id,
                label_path=aoi_shp, overwrite=overwrite,
            )

            if _is_all_nodata(image_path):
                logger.warning("Tile %s is all-nodata — skipping", tile_id)
                continue

            with rasterio.open(image_path) as ref:
                ref_shape = (ref.height, ref.width)
                ref_transform = ref.transform
                ref_crs = ref.crs

            cloud_path = converter.extract_cloud_mask(
                best.path, scene, tile_id=tile_id,
                ref_shape=ref_shape, ref_transform=ref_transform,
                ref_crs=ref_crs, label_path=aoi_shp, overwrite=overwrite,
            )

            valid_images.append(image_path)
            valid_clouds.append(cloud_path)
            valid_tile_ids.append(tile_id)

        except Exception as exc:
            logger.error("Failed to extract tile %s: %s", tile_id, exc)

    if not valid_images:
        return None, None, [], safe_names

    # Merge multi-tile results
    if len(valid_images) == 1:
        merged_image = valid_images[0]
        merged_cloud = valid_clouds[0]
    else:
        merged_image = _merge_rasters(
            valid_images,
            output_path=processed_dir / "predict_6bands_merged.tif",
        )
        merged_cloud = _merge_cloud_masks(
            valid_clouds,
            output_path=processed_dir / "predict_cloud_merged.tif",
        )

    # Copy/symlink final outputs for QA
    final_image = run_dir / "predict_6bands.tif"
    final_cloud = run_dir / "predict_cloud_mask.tif"
    if not final_image.exists():
        _copy_raster(merged_image, final_image)
    if not final_cloud.exists():
        _copy_raster(merged_cloud, final_cloud)

    return final_image, final_cloud, valid_tile_ids, safe_names


def _copy_raster(src_path: Path, dst_path: Path) -> None:
    """Copy a raster file (preserves all geospatial metadata)."""
    with rasterio.open(src_path) as src:
        profile = src.profile.copy()
        data = src.read()
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(data)


# ──────────────────────────────────────────────────────────────────────
# 3. Chipping
# ──────────────────────────────────────────────────────────────────────

def chip_scene(
    image_path: Path,
    chips_dir: Path,
    chip_size: int = 512,
    overlap: int = 256,
) -> List[Tuple[int, int, Path, float]]:
    """Tile a 6-band raster into 512x512 chips for inference.

    Uses a low min_valid_ratio (0.1) to keep as many chips as possible.
    """
    tiler = ImageTiler(
        chip_size=chip_size,
        overlap=overlap,
        min_valid_ratio=0.1,
    )
    accepted = tiler.tile(image_path, chips_dir, scene_id="predict")
    logger.info("Created %d chips from %s", len(accepted), image_path.name)
    return accepted


# ──────────────────────────────────────────────────────────────────────
# 4. Batch inference
# ──────────────────────────────────────────────────────────────────────

def run_inference(
    chip_paths: List[Path],
    checkpoint: Path,
    device: str = "cuda",
    batch_size: int = 8,
) -> List[np.ndarray]:
    """Run model inference on a list of chip paths.

    Returns a list of burn-class probability arrays (H, W) in float32.
    """
    logger.info("Loading checkpoint: %s", checkpoint)
    model = SemanticSegmentationTask.load_from_checkpoint(str(checkpoint))
    model.eval()
    model.to(device)

    probabilities: List[np.ndarray] = []

    with torch.no_grad():
        for i in range(0, len(chip_paths), batch_size):
            batch_paths = chip_paths[i : i + batch_size]
            batch_chips = []

            for cp in batch_paths:
                with rasterio.open(cp) as src:
                    chip = src.read().astype(np.float32)
                chip_norm = normalize_chip(chip)
                batch_chips.append(chip_norm)

            batch_tensor = torch.from_numpy(
                np.stack(batch_chips, axis=0)
            ).to(device)

            output = model(batch_tensor)
            if hasattr(output, "output"):
                logits = output.output
            else:
                logits = output

            # Softmax → burn class probability (index 1)
            probs = torch.softmax(logits, dim=1)[:, 1, :, :]
            probs_np = probs.cpu().numpy()

            for j in range(probs_np.shape[0]):
                probabilities.append(probs_np[j])

            if (i + batch_size) % (batch_size * 10) == 0 or i == 0:
                logger.info(
                    "  Inference progress: %d / %d chips",
                    min(i + batch_size, len(chip_paths)), len(chip_paths),
                )

    logger.info("Inference complete: %d chips processed", len(chip_paths))
    return probabilities


# ──────────────────────────────────────────────────────────────────────
# 5. Mosaic predictions (overlap averaging)
# ──────────────────────────────────────────────────────────────────────

def mosaic_predictions(
    chip_infos: List[Tuple[int, int, Path, float]],
    probabilities: List[np.ndarray],
    reference_image: Path,
    output_dir: Path,
    run_id: str,
    threshold: float = 0.5,
    cloud_mask_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Mosaic chip predictions back to full raster extent.

    Uses overlap averaging: accumulates burn probabilities and counts,
    then computes mean probability before thresholding.

    Returns:
        (pred_path, prob_path)
    """
    with rasterio.open(reference_image) as ref:
        full_height = ref.height
        full_width = ref.width
        ref_profile = ref.profile.copy()
        ref_transform = ref.transform
        ref_crs = ref.crs

    # Allocate accumulation arrays
    prob_sum = np.zeros((full_height, full_width), dtype=np.float64)
    count = np.zeros((full_height, full_width), dtype=np.int32)

    for (row_idx, col_idx, chip_path, _), prob in zip(chip_infos, probabilities):
        # Read chip transform to find its position in the full raster
        with rasterio.open(chip_path) as src:
            chip_transform = src.transform
            chip_h = src.height
            chip_w = src.width

        # Compute pixel offset in full raster
        col_off = round((chip_transform.c - ref_transform.c) / ref_transform.a)
        row_off = round((chip_transform.f - ref_transform.f) / ref_transform.e)

        # Clip to raster bounds
        src_row_start = max(0, -row_off)
        src_col_start = max(0, -col_off)
        dst_row_start = max(0, row_off)
        dst_col_start = max(0, col_off)
        dst_row_end = min(full_height, row_off + chip_h)
        dst_col_end = min(full_width, col_off + chip_w)
        src_row_end = src_row_start + (dst_row_end - dst_row_start)
        src_col_end = src_col_start + (dst_col_end - dst_col_start)

        if dst_row_end <= dst_row_start or dst_col_end <= dst_col_start:
            continue

        chip_prob = prob[src_row_start:src_row_end, src_col_start:src_col_end]

        # Only accumulate non-NaN pixels
        valid = ~np.isnan(chip_prob)
        prob_sum[dst_row_start:dst_row_end, dst_col_start:dst_col_end] += np.where(
            valid, chip_prob, 0.0,
        )
        count[dst_row_start:dst_row_end, dst_col_start:dst_col_end] += valid.astype(
            np.int32
        )

    # Compute mean probability
    with np.errstate(divide="ignore", invalid="ignore"):
        prob_map = np.where(count > 0, prob_sum / count, np.nan).astype(np.float32)

    # Binary mask
    pred_mask = np.where(count > 0, (prob_map >= threshold).astype(np.uint8), 255)

    # Apply cloud mask if provided
    if cloud_mask_path is not None and cloud_mask_path.exists():
        with rasterio.open(cloud_mask_path) as cm:
            cloud_valid = cm.read(1)
        cloud_invalid = cloud_valid == 0
        pred_mask[cloud_invalid] = 255
        prob_map[cloud_invalid] = np.nan

    # Write probability map
    prob_path = output_dir / f"{run_id}_prob.tif"
    prob_profile = ref_profile.copy()
    prob_profile.update(
        count=1, dtype="float32", nodata=np.nan,
        compress="lzw", predictor=3,
    )
    with rasterio.open(prob_path, "w", **prob_profile) as dst:
        dst.write(prob_map[np.newaxis, :, :])
    logger.info("Wrote probability map: %s", prob_path)

    # Write binary prediction mask
    pred_path = output_dir / f"{run_id}_pred.tif"
    pred_profile = ref_profile.copy()
    pred_profile.update(
        count=1, dtype="uint8", nodata=255,
        compress="lzw", predictor=2,
    )
    with rasterio.open(pred_path, "w", **pred_profile) as dst:
        dst.write(pred_mask[np.newaxis, :, :])
    logger.info("Wrote prediction mask: %s", pred_path)

    return pred_path, prob_path


# ──────────────────────────────────────────────────────────────────────
# 6. Main orchestrator
# ──────────────────────────────────────────────────────────────────────

def predict_scene(
    aoi_path: Path,
    prediction_date: date,
    checkpoint: Path,
    output_dir: Path,
    date_tolerance: int = 1,
    chip_size: int = 512,
    overlap: int = 256,
    threshold: float = 0.5,
    device: str = "cuda",
    batch_size: int = 8,
) -> dict:
    """Main prediction orchestrator.

    Args:
        aoi_path: Path to AOI geometry file (.shp, .gpkg, .geojson).
        prediction_date: Target Sentinel-2 acquisition date.
        checkpoint: Path to trained model checkpoint (.ckpt).
        output_dir: Root output directory.
        date_tolerance: Date search window in days.
        chip_size: Chip size in pixels.
        overlap: Overlap between chips in pixels.
        threshold: Burn probability threshold.
        device: 'cuda' or 'cpu'.
        batch_size: Inference batch size.

    Returns:
        Metadata dictionary with run information.
    """
    t0 = time.time()

    # Build run ID from AOI name + date
    aoi_stem = Path(aoi_path).stem
    date_str = prediction_date.strftime("%Y%m%d")
    run_id = f"{aoi_stem}_{date_str}"
    run_dir = ensure_dir(Path(output_dir) / run_id)

    logger.info("=" * 60)
    logger.info("Prediction pipeline: %s", run_id)
    logger.info("  AOI: %s", aoi_path)
    logger.info("  Date: %s", prediction_date)
    logger.info("  Checkpoint: %s", checkpoint)
    logger.info("=" * 60)

    # Step 1: Load AOI
    logger.info("Step 1: Loading AOI...")
    aoi_gdf = load_aoi(aoi_path)

    # Step 2-3: Discover tiles, extract 6-band + cloud mask
    logger.info("Step 2-3: Extracting Sentinel-2 data...")
    image_path, cloud_path, tile_ids, safe_names = extract_scene(
        aoi_gdf, prediction_date, run_dir,
        date_tolerance=date_tolerance,
    )
    if image_path is None:
        logger.error("No usable Sentinel-2 data found. Aborting.")
        return {"error": "No usable Sentinel-2 data found"}

    # Step 4: Chip
    logger.info("Step 4: Tiling into %dx%d chips (overlap=%d)...", chip_size, chip_size, overlap)
    chips_dir = ensure_dir(run_dir / "chips")
    chip_infos = chip_scene(image_path, chips_dir, chip_size, overlap)
    if not chip_infos:
        logger.error("No valid chips produced. Aborting.")
        return {"error": "No valid chips produced"}

    chip_paths = [info[2] for info in chip_infos]

    # Step 5: Inference
    logger.info("Step 5: Running inference on %d chips...", len(chip_paths))
    probabilities = run_inference(chip_paths, checkpoint, device, batch_size)

    # Step 6-7: Mosaic + cloud mask
    logger.info("Step 6-7: Mosaicking predictions...")
    pred_path, prob_path = mosaic_predictions(
        chip_infos, probabilities, image_path, run_dir,
        run_id, threshold, cloud_mask_path=cloud_path,
    )

    # Compute summary stats
    with rasterio.open(pred_path) as src:
        pred_data = src.read(1)
        raster_shape = [src.height, src.width]
        crs_str = str(src.crs)
        pixel_res = abs(src.transform.a)

    valid_mask = pred_data != 255
    total_valid = int(np.sum(valid_mask))
    total_burn = int(np.sum(pred_data[valid_mask] == 1))
    # Area in hectares: pixel_count * (pixel_res_m^2) / 10000
    burn_area_ha = round(total_burn * (pixel_res ** 2) / 10000, 2)

    elapsed = round(time.time() - t0, 1)

    # Write metadata
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "aoi_file": str(aoi_path),
        "prediction_date": prediction_date.isoformat(),
        "checkpoint": Path(checkpoint).name,
        "mgrs_tiles": tile_ids,
        "safe_archives": safe_names,
        "num_chips": len(chip_paths),
        "raster_shape": raster_shape,
        "crs": crs_str,
        "threshold": threshold,
        "overlap": overlap,
        "chip_size": chip_size,
        "total_burn_pixels": total_burn,
        "total_valid_pixels": total_valid,
        "burn_area_ha": burn_area_ha,
        "processing_time_sec": elapsed,
        "outputs": {
            "pred": str(pred_path),
            "prob": str(prob_path),
            "image_6bands": str(image_path),
            "cloud_mask": str(cloud_path),
        },
    }

    meta_path = run_dir / "predict_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2))
    logger.info("Wrote metadata: %s", meta_path)

    logger.info("=" * 60)
    logger.info("DONE in %.1f sec", elapsed)
    logger.info("  Tiles: %s", tile_ids)
    logger.info("  Chips: %d", len(chip_paths))
    logger.info("  Burn pixels: %d (%.2f ha)", total_burn, burn_area_ha)
    logger.info("  Pred: %s", pred_path)
    logger.info("  Prob: %s", prob_path)
    logger.info("=" * 60)

    return metadata


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Predict burn scars from AOI + date using a trained Prithvi model.",
    )
    p.add_argument(
        "--aoi", type=Path, required=True,
        help="AOI geometry file (.shp, .gpkg, .geojson)",
    )
    p.add_argument(
        "--date", type=str, required=True,
        help="Prediction date (YYYY-MM-DD)",
    )
    p.add_argument(
        "--checkpoint", type=Path, required=True,
        help="Trained model checkpoint (.ckpt)",
    )
    p.add_argument(
        "--output", type=Path, default=Path("outputs/predictions"),
        help="Output directory (default: outputs/predictions)",
    )
    p.add_argument(
        "--date_tolerance", type=int, default=1,
        help="Date search window in days (default: 1)",
    )
    p.add_argument(
        "--chip_size", type=int, default=512,
        help="Chip size in pixels (default: 512)",
    )
    p.add_argument(
        "--overlap", type=int, default=256,
        help="Overlap between chips in pixels (default: 256)",
    )
    p.add_argument(
        "--threshold", type=float, default=0.5,
        help="Burn probability threshold (default: 0.5)",
    )
    p.add_argument(
        "--device", default="cuda", choices=["cuda", "cpu"],
        help="Device for inference (default: cuda)",
    )
    p.add_argument(
        "--batch_size", type=int, default=8,
        help="Inference batch size (default: 8)",
    )
    p.add_argument(
        "--verbose", action="store_true",
        help="Enable debug logging",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)

    # Parse date
    try:
        prediction_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    except ValueError:
        logger.error("Invalid date format: %s (expected YYYY-MM-DD)", args.date)
        return 1

    if not args.checkpoint.exists():
        logger.error("Checkpoint not found: %s", args.checkpoint)
        return 1

    if not args.aoi.exists():
        logger.error("AOI file not found: %s", args.aoi)
        return 1

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    result = predict_scene(
        aoi_path=args.aoi,
        prediction_date=prediction_date,
        checkpoint=args.checkpoint,
        output_dir=args.output,
        date_tolerance=args.date_tolerance,
        chip_size=args.chip_size,
        overlap=args.overlap,
        threshold=args.threshold,
        device=device,
        batch_size=args.batch_size,
    )

    if "error" in result:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
