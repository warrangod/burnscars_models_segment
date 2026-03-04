"""
fix_cloud_masks.py
==================
Regenerate cloud masks with the rio_reproject fix, then update
label_raw and label chips accordingly.

Image chips (6-band) are NOT touched — only cloud masks and labels.

Flow per scene:
  1. Re-extract per-tile cloud masks (overwrite=True)
  2. Re-merge cloud masks (multi-tile scenes)
  3. Re-rasterize label_raw (burn polygons + new cloud/nodata → -1)
  4. Re-chip labels at existing chip positions

Usage (inside Docker):
    python fix_cloud_masks.py [--dry-run] [--scene SCENE_ID]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data_preprocessing import (
    SceneInfo,
    Sentinel2ToPrithviConverter,
    retrieve_all_safe_candidates,
)
from dataset_preparation import (
    _ensure_same_crs,
    _is_all_nodata,
    _merge_cloud_masks,
    discover_scenes,
    rasterize_label,
)
from tiling import LabelTiler, _generate_windows

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fix_cloud_masks")

# ── Paths (match Makefile defaults) ──
INPUT_DIR = Path("data/raw/change-detection")
PROCESSED_DIR = Path("data/processed")
LABELS_RAW_DIR = Path("data/labels_raw")
CHIPS_DIR = Path("data/chips")
LABELS_DIR = Path("data/labels")

CHIP_SIZE = 512
OVERLAP = 256
MIN_BURN_PIXELS = 10


def find_per_tile_cloud_masks(scene_id: str) -> List[Path]:
    """Find existing per-tile cloud mask files for a scene."""
    pattern = f"{scene_id}_T*_cloud_mask.tif"
    masks = sorted(PROCESSED_DIR.glob(pattern))
    # Also pick up suffix variants like _0_cloud_mask, _1_cloud_mask
    pattern2 = f"{scene_id}_T*_*_cloud_mask.tif"
    masks2 = sorted(PROCESSED_DIR.glob(pattern2))
    # Deduplicate, exclude _reproj, _merged, _OLD, _NEW
    seen = set()
    result = []
    for p in masks + masks2:
        if any(tag in p.stem for tag in ("_reproj", "_merged", "_OLD", "_NEW")):
            continue
        if p not in seen:
            seen.add(p)
            result.append(p)
    return result


def extract_tile_id_and_suffix(cloud_mask_path: Path, scene_id: str) -> Tuple[str, str]:
    """Parse tile_id and suffix from cloud mask filename.

    Example: W2B_W2B-47PRT-Mar25_T47PRT_cloud_mask.tif → (T47PRT, "")
             W2B_W2B-47PRT-Mar25_T48PTB_0_cloud_mask.tif → (T48PTB, "_0")
    """
    stem = cloud_mask_path.stem  # e.g. W2B_W2B-47PRT-Mar25_T47PRT_cloud_mask
    # Remove scene_id prefix and _cloud_mask suffix
    mid = stem.replace(f"{scene_id}_", "", 1).replace("_cloud_mask", "")
    # mid is now e.g. "T47PRT" or "T48PTB_0"
    parts = mid.split("_")
    tile_id = parts[0]
    suffix = f"_{parts[1]}" if len(parts) > 1 else ""
    return tile_id, suffix


def get_image_clip_path(scene_id: str, tile_id: str, suffix: str) -> Path:
    """Get the 6-band clip path for a given scene/tile/suffix."""
    return PROCESSED_DIR / f"{scene_id}_{tile_id}{suffix}_6bands_clip.tif"


def regenerate_cloud_masks_for_scene(
    scene: SceneInfo,
    converter: Sentinel2ToPrithviConverter,
    dry_run: bool = False,
) -> List[Path]:
    """Regenerate all per-tile cloud masks for one scene."""
    existing = find_per_tile_cloud_masks(scene.scene_id)
    if not existing:
        logger.warning("No existing cloud masks for %s — skipping", scene.scene_id)
        return []

    logger.info(
        "Scene %s: %d per-tile cloud masks to regenerate",
        scene.scene_id, len(existing),
    )

    new_masks: List[Path] = []
    for mask_path in existing:
        tile_id, suffix = extract_tile_id_and_suffix(mask_path, scene.scene_id)
        image_path = get_image_clip_path(scene.scene_id, tile_id, suffix)

        if not image_path.exists():
            logger.warning("  6-band clip missing: %s — skip tile", image_path.name)
            continue

        with rasterio.open(image_path) as ref:
            ref_shape = (ref.height, ref.width)
            ref_transform = ref.transform
            ref_crs = ref.crs

        # Find SAFE
        candidates = retrieve_all_safe_candidates(tile_id, scene.post_date)
        if not candidates:
            logger.warning("  No SAFE for %s on %s — skip", tile_id, scene.post_date)
            continue

        # Use the candidate matching the suffix index
        idx = int(suffix.replace("_", "") or "0") if suffix else 0
        if idx >= len(candidates):
            idx = 0
        safe_path = candidates[idx].path

        logger.info(
            "  %s (suffix=%r) → SAFE: %s",
            tile_id, suffix, safe_path.name,
        )

        if dry_run:
            new_masks.append(mask_path)
            continue

        out_path = converter.extract_cloud_mask(
            safe_path, scene,
            tile_id=tile_id,
            ref_shape=ref_shape,
            ref_transform=ref_transform,
            ref_crs=ref_crs,
            label_path=scene.label_path,
            overwrite=True,
            safe_suffix=suffix,
        )
        new_masks.append(out_path)

    return new_masks


def remerge_cloud_masks(scene_id: str, tile_masks: List[Path]) -> Path:
    """Re-merge per-tile cloud masks into a single merged cloud mask."""
    merged_path = PROCESSED_DIR / f"{scene_id}_merged_cloud.tif"

    if len(tile_masks) == 1:
        # Single tile — the per-tile mask IS the merged mask
        return tile_masks[0]

    # Filter out all-zero masks and reproj variants
    valid = [p for p in tile_masks if p.exists()]
    if not valid:
        raise RuntimeError(f"No valid cloud masks to merge for {scene_id}")

    return _merge_cloud_masks(valid, merged_path)


def get_merged_image(scene_id: str) -> Path:
    """Find the merged 6-band image (or single-tile clip) for a scene."""
    merged = PROCESSED_DIR / f"{scene_id}_merged_6bands.tif"
    if merged.exists():
        return merged
    # Single-tile fallback: find the only _6bands_clip file
    clips = sorted(PROCESSED_DIR.glob(f"{scene_id}_T*_6bands_clip.tif"))
    clips = [c for c in clips if "_reproj" not in c.stem]
    if clips:
        return clips[0]
    raise FileNotFoundError(f"No merged/clip image for {scene_id}")


def rechip_labels(
    scene_id: str,
    label_raw_path: Path,
) -> int:
    """Re-chip labels at positions where image chips already exist.

    Only overwrites label chips; image chips are untouched.
    """
    # Discover existing image chip positions
    img_chips = sorted(CHIPS_DIR.glob(f"{scene_id}_r*_c*.tif"))
    if not img_chips:
        logger.warning("No image chips for %s", scene_id)
        return 0

    positions = []
    for p in img_chips:
        # Parse r{row}_c{col} from filename
        parts = p.stem.split("_")
        row_part = [x for x in parts if x.startswith("r") and len(x) == 4]
        col_part = [x for x in parts if x.startswith("c") and len(x) == 4]
        if row_part and col_part:
            r = int(row_part[0][1:])
            c = int(col_part[0][1:])
            positions.append((r, c))

    logger.info(
        "  Re-chipping %d label positions for %s",
        len(positions), scene_id,
    )

    lbl_tiler = LabelTiler(CHIP_SIZE, OVERLAP, min_burn_pixels=0)
    accepted = lbl_tiler.tile(
        label_raw_path,
        accepted_positions=positions,
        output_dir=LABELS_DIR,
        scene_id=scene_id,
    )
    return len(accepted)


def main():
    parser = argparse.ArgumentParser(description="Regenerate cloud masks and update labels")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done")
    parser.add_argument("--scene", type=str, default=None, help="Process only this scene_id")
    args = parser.parse_args()

    scenes = discover_scenes(INPUT_DIR)
    if not scenes:
        logger.error("No scenes discovered in %s", INPUT_DIR)
        sys.exit(1)

    if args.scene:
        scenes = [s for s in scenes if s.scene_id == args.scene]
        if not scenes:
            logger.error("Scene %s not found", args.scene)
            sys.exit(1)

    converter = Sentinel2ToPrithviConverter(output_dir=PROCESSED_DIR)

    summary: Dict[str, dict] = {}
    for scene in scenes:
        logger.info("=" * 60)
        logger.info("Processing scene: %s", scene.scene_id)
        logger.info("=" * 60)

        # Step 1: Regenerate per-tile cloud masks
        tile_masks = regenerate_cloud_masks_for_scene(
            scene, converter, dry_run=args.dry_run,
        )
        if not tile_masks:
            logger.warning("No cloud masks regenerated for %s", scene.scene_id)
            summary[scene.scene_id] = {"status": "skipped", "reason": "no masks"}
            continue

        if args.dry_run:
            logger.info("  [DRY-RUN] Would regenerate %d masks", len(tile_masks))
            summary[scene.scene_id] = {"status": "dry-run", "masks": len(tile_masks)}
            continue

        # Step 2: Re-merge cloud masks
        try:
            merged_cloud = remerge_cloud_masks(scene.scene_id, tile_masks)
        except Exception as e:
            logger.error("  Merge failed: %s", e)
            summary[scene.scene_id] = {"status": "error", "reason": str(e)}
            continue

        # Step 3: Re-rasterize label_raw
        label_raw_path = LABELS_RAW_DIR / f"{scene.scene_id}_label.tif"
        try:
            merged_image = get_merged_image(scene.scene_id)
            rasterize_label(
                vector_path=scene.label_path,
                reference_raster=merged_image,
                cloud_mask_path=merged_cloud,
                output_path=label_raw_path,
            )
        except Exception as e:
            logger.error("  Label rasterization failed: %s", e)
            summary[scene.scene_id] = {"status": "error", "reason": str(e)}
            continue

        # Quick stats on new label
        with rasterio.open(label_raw_path) as lbl:
            lbl_data = lbl.read(1)
        n_ignore = int(np.sum(lbl_data == -1))
        n_burn = int(np.sum(lbl_data == 1))
        n_total = lbl_data.size
        logger.info(
            "  Label stats: burn=%d (%.2f%%)  ignore=%d (%.2f%%)  total=%d",
            n_burn, 100 * n_burn / n_total,
            n_ignore, 100 * n_ignore / n_total,
            n_total,
        )

        # Step 4: Re-chip labels
        n_chips = rechip_labels(scene.scene_id, label_raw_path)

        summary[scene.scene_id] = {
            "status": "ok",
            "masks": len(tile_masks),
            "burn_px": n_burn,
            "ignore_pct": f"{100 * n_ignore / n_total:.2f}%",
            "label_chips": n_chips,
        }

    # Print summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    for sid, info in summary.items():
        logger.info("  %-45s %s", sid, info)


if __name__ == "__main__":
    main()
