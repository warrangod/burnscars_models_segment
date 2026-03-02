"""
dataset_preparation.py
======================
Main CLI pipeline: discover scenes → extract 6 bands + cloud mask →
rasterize labels (int8: {-1,0,1}) → chip to 512×512 → split scenes →
write manifests.

Usage:
    python src/dataset_preparation.py \\
        --input_dir  data/raw/change-detection \\
        --output_dir data \\
        --chip_size  512 \\
        --overlap    0 \\
        --min_valid_pixels 0.5 \\
        --min_burn_pixels  10 \\
        --train_ratio 0.70 \\
        --val_ratio   0.15 \\
        --seed        42 \\
        --verbose
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize as rio_rasterize
from rasterio.transform import from_bounds
from shapely.geometry import mapping

from data_preprocessing import (
    SceneInfo,
    Sentinel2ToPrithviConverter,
    find_safe_directory,
)
from tiling import ChipPair, tile_scene_pair
from utils import ensure_dir, setup_logging

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# 1. Scene discovery
# ──────────────────────────────────────────────────────────────────────

# Map top-level directory names to category labels
CATEGORY_MAP = {
    "GW2B": "GW2B",
    "W2B": "W2B",
    "GWLBDB2B": "GWLBDB2B",
}
EXCLUDED_CATEGORIES = {"Negative"}

# Regex patterns for post TCI filename OR scene dirname → (tile_id, post_date)
# Pattern A: T47PRS_20250125_TCI_10m_post.tif  (GW2B full-tile)
_PATTERN_A = re.compile(r"(T\d{2}[A-Z]{3})_(\d{8})_TCI_10m")
# Pattern B: S2A_T47PRS_20250214T034131_TCI_10m.tif
_PATTERN_B = re.compile(r"S2[AB]_T([A-Z0-9]{5})_(\d{8})T\d{6}_TCI_10m")
# Pattern D: scene dirname T47PRS_20250209_20250214_1  (GWLBDB2B R1/R2 crops)
#   → tile=T47PRS, post_date=20250214 (second date)
_PATTERN_D = re.compile(r"^(T\d{2}[A-Z]{3})_(\d{8})_(\d{8})_\d+$")


def discover_scenes(input_dir: Path) -> List[SceneInfo]:
    """
    Walk input_dir (raw/change-detection/) and collect all valid scenes.

    Handles directory layouts:
      GW2B/{scene}/               — full-tile scenes
      GWLBDB2B/R1/{scene}/        — AOI crops, tile+date in scene dirname
      GWLBDB2B/R2/{scene}/        — same
      GWLBDB2B/R3/{scene}/        — place-name scenes (Pattern C)
    """
    scenes: List[SceneInfo] = []
    input_dir = Path(input_dir)

    for cat_dir in sorted(input_dir.iterdir()):
        if not cat_dir.is_dir():
            continue
        category = cat_dir.name
        if category in EXCLUDED_CATEGORIES:
            logger.info("Skipping excluded category: %s", category)
            continue
        if category not in CATEGORY_MAP:
            logger.debug("Unknown category dir, skipping: %s", category)
            continue

        # Collect scene dirs: may be direct children OR children of R1/R2/R3 sub-dirs
        scene_dirs: List[Tuple[Path, str]] = []  # (scene_path, sub_group)
        for child in sorted(cat_dir.iterdir()):
            if not child.is_dir():
                continue
            if child.name.upper() in ("R1", "R2", "R3"):
                for sub in sorted(child.iterdir()):
                    if sub.is_dir():
                        scene_dirs.append((sub, child.name))
            else:
                scene_dirs.append((child, ""))

        for scene_dir, sub_group in scene_dirs:
            # ── post TCI ──
            post_tci = _find_tci(scene_dir / "post")
            if post_tci is None:
                logger.warning("No post TCI in %s — skipping", scene_dir)
                continue

            # ── pre TCI (optional) ──
            pre_tci = _find_tci(scene_dir / "pre")
            if pre_tci is None:
                logger.debug("No pre TCI in %s", scene_dir)

            # ── label file ──
            label_path = _find_label(scene_dir)
            if label_path is None:
                logger.warning("No label file in %s — skipping", scene_dir)
                continue

            # ── tile_id + date ──
            tile_id, post_date = parse_tile_and_date(post_tci, scene_dir)
            is_aoi = category == "GWLBDB2B"

            # Build a unique scene_id using the scene dirname (avoids collisions)
            safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", scene_dir.name)
            scene_id = f"{category}_{sub_group}_{safe_name}" if sub_group else f"{category}_{safe_name}"

            scenes.append(
                SceneInfo(
                    scene_id=scene_id,
                    category=CATEGORY_MAP[category],
                    pre_tci=pre_tci or Path(""),
                    post_tci=post_tci,
                    label_path=label_path,
                    tile_id=tile_id,
                    post_date=post_date,
                    is_aoi_crop=is_aoi,
                )
            )

    logger.info("Discovered %d scenes in %s", len(scenes), input_dir)
    return scenes


def _find_tci(directory: Path) -> Optional[Path]:
    """Return the first .tif file in directory (case-insensitive), or None."""
    if not directory.is_dir():
        return None
    for f in sorted(directory.iterdir()):
        if f.suffix.lower() == ".tif":
            return f
    return None


def _find_label(scene_dir: Path) -> Optional[Path]:
    """
    Find the label file inside scene_dir/label/ (case-insensitive).
    Prefers .shp; falls back to .gpkg.
    """
    label_dir = _find_dir_case_insensitive(scene_dir, "label")
    if label_dir is None:
        return None
    # Prefer .shp
    for ext in (".shp", ".gpkg"):
        hits = sorted(label_dir.glob(f"*{ext}"))
        if hits:
            return hits[0]
    return None


def _find_dir_case_insensitive(parent: Path, name: str) -> Optional[Path]:
    """Return first child directory of parent whose name matches `name` (case-insensitive)."""
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() == name.lower():
            return child
    return None


# ──────────────────────────────────────────────────────────────────────
# 2. Tile/date parsing
# ──────────────────────────────────────────────────────────────────────

def parse_tile_and_date(
    tci_path: Path,
    scene_dir: Optional[Path] = None,
) -> Tuple[Optional[str], Optional[date]]:
    """
    Extract (tile_id, post_date) from TCI filename, with fallback to scene dirname.

    Pattern A: T47PRS_20250125_TCI_10m_post.tif
    Pattern B: S2A_T47PRS_20250214T034131_TCI_10m.tif
    Pattern D: TCI filename like T47PRS_20250125_1.tif
               OR scene dirname like T47PRS_20250209_20250214_1
               → tile=T47PRS, post_date=20250214 (second date in dirname)
    Pattern C: place-name filename (khonkaen_20260105.tif)
               → tile=None (requires spatial lookup, handled in pipeline)
    """
    name = tci_path.stem

    # Pattern A
    m = _PATTERN_A.search(name)
    if m:
        return m.group(1), datetime.strptime(m.group(2), "%Y%m%d").date()

    # Pattern B
    m = _PATTERN_B.search(name)
    if m:
        return f"T{m.group(1)}", datetime.strptime(m.group(2), "%Y%m%d").date()

    # Pattern D: try scene dirname  (T47PRS_20250209_20250214_1)
    if scene_dir is not None:
        m = _PATTERN_D.match(scene_dir.name)
        if m:
            tile_id   = m.group(1)                                    # T47PRS
            post_date = datetime.strptime(m.group(3), "%Y%m%d").date()  # second date
            return tile_id, post_date

    # Pattern C — no tile derivable from filename or dirname
    logger.info("Pattern C scene '%s' — tile_id unknown, will need spatial lookup", tci_path.name)
    return None, None


# ──────────────────────────────────────────────────────────────────────
# 3. Label rasterization  (int8: {-1, 0, 1})
# ──────────────────────────────────────────────────────────────────────

def rasterize_label(
    vector_path: Path,
    reference_raster: Path,
    cloud_mask_path: Optional[Path],
    output_path: Path,
) -> Path:
    """
    Burn vector polygons → int8 label raster aligned to reference_raster.

    Value convention:
        1   = burn scar  (polygon interior)
        0   = not burned (background)
       -1   = missing data (cloud/shadow OR all-NaN in image bands)

    Args:
        vector_path:      .shp or .gpkg label file
        reference_raster: 6-band image GeoTIFF (sets grid, CRS, transform)
        cloud_mask_path:  uint8 cloud mask (1=valid, 0=cloud/shadow), or None
        output_path:      where to write the int8 label GeoTIFF
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Read vector
    layer = "polygons" if vector_path.suffix.lower() == ".gpkg" else None
    gdf = _load_vector(vector_path, layer=layer)

    with rasterio.open(reference_raster) as ref:
        transform = ref.transform
        crs = ref.crs
        height = ref.height
        width = ref.width
        image_data = ref.read()   # (bands, H, W) — float32

    # Reproject vector to raster CRS
    if gdf.crs is not None and gdf.crs != crs:
        gdf = gdf.to_crs(crs)

    # ── Step 3: Rasterize polygons → 0/1 ──
    shapes = [(mapping(geom), 1) for geom in gdf.geometry if geom is not None and not geom.is_empty]
    label = np.zeros((height, width), dtype=np.int8)
    if shapes:
        burned = rio_rasterize(
            shapes,
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype=np.int8,
            all_touched=False,
        )
        label = burned.astype(np.int8)

    # ── Steps 5-6: Apply cloud mask + instrument nodata → -1 ──
    # Instrument nodata: pixels where ALL 6 bands are NaN
    image_nodata = np.all(np.isnan(image_data), axis=0)   # (H, W)

    if cloud_mask_path is not None and Path(cloud_mask_path).exists():
        with rasterio.open(cloud_mask_path) as cm:
            cloud_valid = cm.read(1)   # uint8: 1=valid, 0=cloud
        cloud_invalid = cloud_valid == 0
    else:
        logger.warning("No cloud mask for %s — only instrument nodata applied", output_path.stem)
        cloud_invalid = np.zeros((height, width), dtype=bool)

    # Cloud takes precedence over burn polygon (overrides 1 → -1)
    label[cloud_invalid | image_nodata] = -1

    # ── Write ──
    profile = {
        "driver":    "GTiff",
        "count":     1,
        "dtype":     "int8",
        "height":    height,
        "width":     width,
        "transform": transform,
        "crs":       crs,
        "nodata":    -1,
        "compress":  "lzw",
        "predictor": 2,
    }
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(label[np.newaxis, :, :])

    logger.info("Label rasterized → %s", output_path)
    return output_path


def _load_vector(vector_path: Path, layer: Optional[str] = None) -> gpd.GeoDataFrame:
    """Load vector file, handling .shp and .gpkg with layer fallback."""
    try:
        if layer:
            return gpd.read_file(str(vector_path), layer=layer)
        return gpd.read_file(str(vector_path))
    except Exception as e:
        logger.warning("Could not read layer='polygons' from %s (%s), trying default", vector_path, e)
        return gpd.read_file(str(vector_path))


# ──────────────────────────────────────────────────────────────────────
# 4. Dataset split (scene-level, stratified by category)
# ──────────────────────────────────────────────────────────────────────

def split_scenes(
    scenes: List[SceneInfo],
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Tuple[List[SceneInfo], List[SceneInfo], List[SceneInfo]]:
    """
    Scene-level stratified split by category.

    Stratification ensures each category (GW2B / W2B / GWLBDB2B)
    is proportionally represented in train / val / test.
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, "Ratios must sum to 1.0"
    train_r, val_r, _ = ratios

    by_cat: Dict[str, List[SceneInfo]] = defaultdict(list)
    for s in scenes:
        by_cat[s.category].append(s)

    rng = random.Random(seed)
    train, val, test = [], [], []

    for cat, cat_scenes in sorted(by_cat.items()):
        rng.shuffle(cat_scenes)
        n = len(cat_scenes)
        n_train = max(1, round(n * train_r))
        n_val   = max(0, round(n * val_r))
        # Ensure at least 1 in test if category has ≥ 2 scenes
        if n >= 2 and n - n_train - n_val < 1:
            n_val = max(0, n_val - 1)

        train.extend(cat_scenes[:n_train])
        val.extend(cat_scenes[n_train:n_train + n_val])
        test.extend(cat_scenes[n_train + n_val:])

    logger.info("Split: train=%d  val=%d  test=%d", len(train), len(val), len(test))
    return train, val, test


# ──────────────────────────────────────────────────────────────────────
# 5. Manifest writing
# ──────────────────────────────────────────────────────────────────────

def save_manifests(
    splits: Dict[str, List[SceneInfo]],
    chip_map: Dict[str, List[ChipPair]],
    output_dir: Path,
) -> None:
    """
    Write train/val/test CSV manifests.

    CSV schema:
        scene_id, category, tile_id, post_date, image_chip, label_chip
    """
    manifests_dir = ensure_dir(Path(output_dir) / "manifests")

    for split_name, scene_list in splits.items():
        out_csv = manifests_dir / f"{split_name}.csv"
        rows_written = 0

        with open(out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["scene_id", "category", "tile_id", "post_date", "image_chip", "label_chip"])

            for scene in scene_list:
                pairs = chip_map.get(scene.scene_id, [])
                for pair in pairs:
                    writer.writerow([
                        pair.scene_id,
                        scene.category,
                        scene.tile_id or "",
                        scene.post_date.isoformat() if scene.post_date else "",
                        str(pair.image_path),
                        str(pair.label_path),
                    ])
                    rows_written += 1

        logger.info("Wrote %s: %d chip pairs", out_csv, rows_written)


# ──────────────────────────────────────────────────────────────────────
# 6. Main pipeline
# ──────────────────────────────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace) -> None:
    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    processed_dir  = ensure_dir(output_dir / "processed")
    labels_raw_dir = ensure_dir(output_dir / "labels_raw")
    chips_dir      = ensure_dir(output_dir / "chips")
    labels_dir     = ensure_dir(output_dir / "labels")

    converter = Sentinel2ToPrithviConverter(output_dir=processed_dir)

    # ── 1. Discover all scenes ──
    logger.info("=" * 60)
    logger.info("Step 1: Discovering scenes in %s", input_dir)
    scenes = discover_scenes(input_dir)
    if not scenes:
        logger.error("No scenes found. Check input_dir path.")
        sys.exit(1)

    # ── 2. Per-scene extraction + rasterization ──
    chip_map: Dict[str, List[ChipPair]] = {}
    failed_scenes: List[str] = []

    logger.info("=" * 60)
    logger.info("Step 2: Extracting bands, cloud masks, and labels")

    for scene in scenes:
        logger.info("-" * 50)
        logger.info("Processing scene: %s  (category=%s)", scene.scene_id, scene.category)

        # ── 2a. Find SAFE directory ──
        if scene.tile_id is None or scene.post_date is None:
            logger.warning(
                "Scene %s has no tile_id/date (Pattern C) — "
                "spatial SAFE lookup not yet implemented, skipping.",
                scene.scene_id,
            )
            failed_scenes.append(scene.scene_id)
            continue

        safe_path = find_safe_directory(scene.tile_id, scene.post_date)
        if safe_path is None:
            logger.warning("SAFE not found for %s — skipping", scene.scene_id)
            failed_scenes.append(scene.scene_id)
            continue

        try:
            # ── 2b. Extract 6-band image  (clipped to label AOI extent) ──
            image_path = converter.extract_6bands(
                safe_path, scene,
                label_path=scene.label_path,
                overwrite=args.overwrite,
            )

            # ── 2c. Extract cloud mask  (same clip as 6-band) ──
            with rasterio.open(image_path) as ref:
                ref_shape = (ref.height, ref.width)
                ref_transform = ref.transform
                ref_crs = ref.crs

            cloud_mask_path = converter.extract_cloud_mask(
                safe_path, scene,
                ref_shape=ref_shape,
                ref_transform=ref_transform,
                ref_crs=ref_crs,
                label_path=scene.label_path,
                overwrite=args.overwrite,
            )

            # ── 2d. Rasterize label (int8 {-1,0,1}) ──
            label_raw_path = labels_raw_dir / f"{scene.scene_id}_label.tif"
            rasterize_label(
                vector_path=scene.label_path,
                reference_raster=image_path,
                cloud_mask_path=cloud_mask_path,
                output_path=label_raw_path,
            )

            # ── 2e. Chip to 512×512 matched pairs ──
            pairs = tile_scene_pair(
                image_path=image_path,
                label_path=label_raw_path,
                chips_dir=chips_dir,
                labels_dir=labels_dir,
                scene_id=scene.scene_id,
                chip_size=args.chip_size,
                overlap=args.overlap,
                min_valid_ratio=args.min_valid_pixels,
                min_burn_pixels=args.min_burn_pixels,
            )
            chip_map[scene.scene_id] = pairs
            logger.info(
                "Scene %s: %d chip pairs generated", scene.scene_id, len(pairs)
            )

        except Exception as exc:
            logger.error("Failed to process scene %s: %s", scene.scene_id, exc, exc_info=True)
            failed_scenes.append(scene.scene_id)

    # ── 3. Split scenes ──
    logger.info("=" * 60)
    logger.info("Step 3: Splitting scenes into train/val/test")

    # Exclude failed scenes from split
    successful_scenes = [s for s in scenes if s.scene_id not in failed_scenes]
    train_scenes, val_scenes, test_scenes = split_scenes(
        successful_scenes,
        ratios=(args.train_ratio, args.val_ratio, 1.0 - args.train_ratio - args.val_ratio),
        seed=args.seed,
    )

    # ── 4. Write manifests ──
    logger.info("=" * 60)
    logger.info("Step 4: Writing manifests")

    save_manifests(
        splits={"train": train_scenes, "val": val_scenes, "test": test_scenes},
        chip_map=chip_map,
        output_dir=output_dir,
    )

    # ── Summary ──
    total_chips = sum(len(v) for v in chip_map.values())
    logger.info("=" * 60)
    logger.info("DONE")
    logger.info("  Scenes discovered  : %d", len(scenes))
    logger.info("  Scenes processed   : %d", len(successful_scenes))
    logger.info("  Scenes failed      : %d  %s", len(failed_scenes), failed_scenes or "")
    logger.info("  Total chip pairs   : %d", total_chips)
    logger.info("  Train scenes       : %d", len(train_scenes))
    logger.info("  Val   scenes       : %d", len(val_scenes))
    logger.info("  Test  scenes       : %d", len(test_scenes))
    logger.info("=" * 60)


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build dataset chips for Prithvi-EO-2.0-300M-BurnScars fine-tuning."
    )
    p.add_argument("--input_dir",        default="data/raw/change-detection",
                   help="Root of labeled change-detection scenes")
    p.add_argument("--output_dir",       default="data",
                   help="Root output directory (chips/, labels/, manifests/ written here)")
    p.add_argument("--chip_size",        type=int,   default=512)
    p.add_argument("--overlap",          type=int,   default=0)
    p.add_argument("--min_valid_pixels", type=float, default=0.50,
                   help="Min fraction of non-NaN pixels to keep an image chip")
    p.add_argument("--min_burn_pixels",  type=int,   default=10,
                   help="Min number of burn pixels (value=1) to keep a label chip")
    p.add_argument("--train_ratio",      type=float, default=0.70)
    p.add_argument("--val_ratio",        type=float, default=0.15)
    p.add_argument("--seed",             type=int,   default=42)
    p.add_argument("--overwrite",        action="store_true",
                   help="Re-extract even if intermediate files already exist (disables cache)")
    p.add_argument("--verbose",          action="store_true")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    setup_logging(verbose=args.verbose)

    # Validate ratios
    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    if test_ratio < 0:
        print("ERROR: train_ratio + val_ratio must be ≤ 1.0", file=sys.stderr)
        sys.exit(1)

    run_pipeline(args)
