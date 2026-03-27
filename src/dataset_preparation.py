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
import multiprocessing
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize as rio_rasterize
from rasterio.merge import merge as rio_merge
from rasterio.warp import calculate_default_transform, reproject
from shapely.geometry import box, mapping

import yaml

from src.data_preprocessing import (
    SceneInfo,
    Sentinel2ToPrithviConverter,
    calculate_aoi_and_date,
    get_tiles_from_aoi,
    fallback_retrieve_sentinel2_local,
    process_scene_from_bands,
    process_scene_raster,
    retrieve_all_safe_candidates,
)
from src.tiling import ChipPair, tile_scene_pair
from src.utils import ensure_dir, setup_logging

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

# Default config path (relative to project root)
_DEFAULT_BANDS_MAP_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "scene_to_bands_map.yaml"


def load_bands_map_config(
    config_path: Optional[Path] = None,
) -> Tuple[Path, Dict[str, Tuple[str, str]]]:
    """Load scene-to-bands mapping config from YAML.

    Returns:
        (processing_base_path, scene_map) where scene_map is
        {scene_id: (area_name, date_str)}.

    Raises:
        FileNotFoundError: If config file or processing base path not found.
    """
    config_path = Path(config_path or _DEFAULT_BANDS_MAP_CONFIG)
    if not config_path.exists():
        raise FileNotFoundError(f"Bands map config not found: {config_path}")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Find the first existing base path
    base_paths = cfg.get("processing_base_paths", [])
    processing_base = None
    for p in base_paths:
        if Path(p).is_dir():
            processing_base = Path(p)
            break

    if processing_base is None:
        raise FileNotFoundError(
            f"No valid processing_base_path found. Tried: {base_paths}"
        )

    # Build scene map: {scene_id: (area, date)}
    scene_map: Dict[str, Tuple[str, str]] = {}
    for scene_id, info in cfg.get("scenes", {}).items():
        scene_map[scene_id] = (info["area"], str(info["date"]))

    logger.info(
        "Loaded bands map: %d scenes, base=%s", len(scene_map), processing_base,
    )
    return processing_base, scene_map


def resolve_bands_dir(
    scene_id: str,
    processing_base: Path,
    scene_map: Dict[str, Tuple[str, str]],
) -> Optional[Path]:
    """Look up band directory for a scene_id.

    Returns the band directory path, or None if scene is not in the map.

    Raises:
        FileNotFoundError: If scene is mapped but the directory doesn't exist.
    """
    if scene_id not in scene_map:
        return None

    area_name, date_str = scene_map[scene_id]
    bands_dir = processing_base / area_name / date_str

    if not bands_dir.is_dir():
        raise FileNotFoundError(
            f"Band directory not found for scene '{scene_id}': {bands_dir}\n"
            f"Please run band generation for ({area_name}, {date_str})"
        )
    return bands_dir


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

            # ── AOI + date ──
            aoi_gdf, post_date = calculate_aoi_and_date(scene_dir, label_path, post_tci)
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
                    post_date=post_date,
                    aoi_bounds=aoi_gdf.total_bounds if aoi_gdf is not None else None,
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
# 2. Cross-tile merge helpers
# ──────────────────────────────────────────────────────────────────────

def _is_all_nodata(raster_path: Path) -> bool:
    """Check if a raster contains only NaN or zero values (no usable data).

    Equivalent to legacy ``is_clipped_all_null`` but simplified for
    GeoTIFF files — no xarray/geotransform dance needed.
    """
    with rasterio.open(raster_path) as src:
        data = src.read()
    return bool(np.all(np.isnan(data) | (data == 0)))


def _reproject_raster(
    src_path: Path,
    dst_crs: rasterio.crs.CRS,
    output_path: Path,
    resampling: Resampling = Resampling.bilinear,
) -> Path:
    """Reproject a raster to a target CRS.

    Writes a new GeoTIFF at output_path and returns the path.
    """
    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds,
        )
        profile = src.profile.copy()
        profile.update(
            crs=dst_crs,
            transform=transform,
            width=width,
            height=height,
            compress="lzw",
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=resampling,
                )
    logger.info("Reprojected %s → %s (CRS: %s)", src_path.name, output_path.name, dst_crs)
    return output_path


def _ensure_same_crs(
    paths: List[Path],
    resampling: Resampling = Resampling.bilinear,
) -> List[Path]:
    """Reproject rasters so all share the CRS of the first file.

    Returns a new list of paths — unchanged for files that already
    match, temporary reprojected files for those that don't.
    """
    if len(paths) <= 1:
        return list(paths)

    with rasterio.open(paths[0]) as ref:
        target_crs = ref.crs

    result: List[Path] = [paths[0]]
    for p in paths[1:]:
        with rasterio.open(p) as src:
            src_crs = src.crs
        if src_crs == target_crs:
            result.append(p)
        else:
            logger.info(
                "CRS mismatch: %s (%s) → reprojecting to %s",
                p.name, src_crs, target_crs,
            )
            reproj_path = p.parent / f"{p.stem}_reproj{p.suffix}"
            _reproject_raster(p, target_crs, reproj_path, resampling)
            result.append(reproj_path)
    return result


def _merge_rasters(
    paths: List[Path],
    output_path: Path,
    nodata: float = float("nan"),
) -> Path:
    """Merge multiple rasters into one using rasterio.merge.

    Automatically reprojects rasters to a common CRS if they differ.
    """
    paths = _ensure_same_crs(paths, resampling=Resampling.bilinear)

    datasets = [rasterio.open(p) for p in paths]
    try:
        profile = datasets[0].profile.copy()
        merged, merged_transform = rio_merge(datasets, nodata=nodata)
    finally:
        for ds in datasets:
            ds.close()

    profile.update(
        height=merged.shape[1],
        width=merged.shape[2],
        transform=merged_transform,
        count=merged.shape[0],
        compress="lzw",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(merged)

    logger.info("Merged %d rasters → %s", len(paths), output_path)
    return output_path


def _merge_cloud_masks(
    paths: List[Path],
    output_path: Path,
) -> Path:
    """Merge multiple uint8 cloud masks (1=valid, 0=cloud).

    Uses ``method='max'`` so that if *any* tile says a pixel is valid
    the merged result keeps it valid.  Reprojects to common CRS if needed.
    """
    # Cloud masks are uint8 — use nearest-neighbor to avoid interpolation artifacts
    paths = _ensure_same_crs(paths, resampling=Resampling.nearest)

    datasets = [rasterio.open(p) for p in paths]
    try:
        profile = datasets[0].profile.copy()
        merged, merged_transform = rio_merge(
            datasets, nodata=0, method="max",
        )
    finally:
        for ds in datasets:
            ds.close()

    profile.update(
        height=merged.shape[1],
        width=merged.shape[2],
        transform=merged_transform,
        count=merged.shape[0],
        compress="lzw",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(merged)

    logger.info("Merged %d cloud masks → %s", len(paths), output_path)
    return output_path


def _merge_same_tile_duplicates(
    paths: List[Path],
    output_path: Path,
    nodata: float = float("nan"),
) -> Path:
    """Merge duplicate SAFE extractions for the same tile.

    Input list must be pre-sorted by quality (best first).
    Uses ``method='first'`` so the first non-nodata pixel wins — effectively
    overlaying the best-quality image on top.
    """
    datasets = [rasterio.open(p) for p in paths]
    try:
        profile = datasets[0].profile.copy()
        merged, merged_transform = rio_merge(
            datasets, nodata=nodata, method="first",
        )
    finally:
        for ds in datasets:
            ds.close()

    profile.update(
        height=merged.shape[1],
        width=merged.shape[2],
        transform=merged_transform,
        count=merged.shape[0],
        compress="lzw",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(merged)

    logger.info(
        "Merged %d same-tile duplicates → %s", len(paths), output_path,
    )
    return output_path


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
        # Align cloud mask to reference raster grid to avoid shape mismatch
        with rasterio.open(cloud_mask_path) as cm:
            cloud_valid = np.zeros((height, width), dtype=np.uint8)
            reproject(
                source=rasterio.band(cm, 1),
                destination=cloud_valid,
                src_transform=cm.transform,
                src_crs=cm.crs,
                dst_transform=transform,
                dst_crs=crs,
                dst_shape=(height, width),
                resampling=Resampling.nearest,  # preserve discrete mask values
            )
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
# 4. Dataset split (chip-level, stratified by category)
# ──────────────────────────────────────────────────────────────────────


@dataclass
class ChipRow:
    """Flat representation of one chip for splitting and manifest writing."""
    scene_id: str
    category: str
    tile_id: str
    post_date: str
    image_chip: str
    label_chip: str


def _flatten_chip_map(
    scenes: List[SceneInfo],
    chip_map: Dict[str, List[ChipPair]],
) -> List[ChipRow]:
    """Flatten scenes + chip_map into a flat list of ChipRow."""
    scene_lookup = {s.scene_id: s for s in scenes}
    rows: List[ChipRow] = []
    for scene_id, pairs in chip_map.items():
        scene = scene_lookup.get(scene_id)
        if scene is None:
            continue
        for pair in pairs:
            rows.append(ChipRow(
                scene_id=pair.scene_id,
                category=scene.category,
                tile_id=pair.tile_id,
                post_date=scene.post_date.isoformat() if scene.post_date else "",
                image_chip=str(pair.image_path),
                label_chip=str(pair.label_path),
            ))
    return rows


def split_chips(
    chip_rows: List[ChipRow],
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, List[ChipRow]]:
    """
    Chip-level stratified split by category.

    All chips are pooled together and shuffled, then split per category
    so that each split (train/val/test) has proportional representation
    of every category.
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, "Ratios must sum to 1.0"
    train_r, val_r, _ = ratios

    by_cat: Dict[str, List[ChipRow]] = defaultdict(list)
    for row in chip_rows:
        by_cat[row.category].append(row)

    rng = random.Random(seed)
    train: List[ChipRow] = []
    val: List[ChipRow] = []
    test: List[ChipRow] = []

    for cat in sorted(by_cat):
        chips = by_cat[cat]
        rng.shuffle(chips)
        n = len(chips)
        n_train = max(1, round(n * train_r))
        n_val = max(1, round(n * val_r)) if n >= 3 else 0

        # Ensure at least 1 in test when enough chips
        if n >= 3 and n - n_train - n_val < 1:
            n_val = max(0, n_val - 1)

        train.extend(chips[:n_train])
        val.extend(chips[n_train:n_train + n_val])
        test.extend(chips[n_train + n_val:])

    logger.info(
        "Chip-level split: train=%d  val=%d  test=%d  (total=%d)",
        len(train), len(val), len(test), len(chip_rows),
    )
    for cat in sorted(by_cat):
        t = sum(1 for r in train if r.category == cat)
        v = sum(1 for r in val if r.category == cat)
        e = sum(1 for r in test if r.category == cat)
        logger.info("  %s: train=%d  val=%d  test=%d", cat, t, v, e)

    return {"train": train, "val": val, "test": test}


def _scan_existing_chips(
    chips_dir: Path,
    labels_dir: Path,
    scenes: List["SceneInfo"],
) -> List[ChipRow]:
    """Rebuild ChipRow list by scanning existing chip/label files on disk."""
    scene_lookup = {s.scene_id: s for s in scenes}
    chip_pattern = re.compile(r"^(.+)_r(\d+)_c(\d+)\.tif$")

    # Index label files for fast lookup
    label_files = {p.name for p in Path(labels_dir).glob("*.tif")}

    rows: List[ChipRow] = []
    for chip_path in sorted(Path(chips_dir).glob("*.tif")):
        m = chip_pattern.match(chip_path.name)
        if not m:
            continue
        scene_id = m.group(1)
        if scene_id not in scene_lookup:
            continue
        # Only keep pairs where label also exists
        if chip_path.name not in label_files:
            continue
        scene = scene_lookup[scene_id]
        rows.append(ChipRow(
            scene_id=scene_id,
            category=scene.category,
            tile_id="final",
            post_date=scene.post_date.isoformat() if scene.post_date else "",
            image_chip=str(chip_path),
            label_chip=str(Path(labels_dir) / chip_path.name),
        ))

    logger.info(
        "Scanned %d chip pairs from disk (%d scenes)",
        len(rows), len({r.scene_id for r in rows}),
    )
    return rows


# ──────────────────────────────────────────────────────────────────────
# 5. Manifest writing
# ──────────────────────────────────────────────────────────────────────

def save_manifests(
    splits: Dict[str, List[ChipRow]],
    output_dir: Path,
) -> None:
    """
    Write train/val/test CSV manifests.

    CSV schema:
        scene_id, category, tile_id, post_date, image_chip, label_chip
    """
    manifests_dir = ensure_dir(Path(output_dir) / "manifests")

    for split_name, chip_rows in splits.items():
        out_csv = manifests_dir / f"{split_name}.csv"

        with open(out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "scene_id", "category", "tile_id",
                "post_date", "image_chip", "label_chip",
            ])
            for row in chip_rows:
                writer.writerow([
                    row.scene_id, row.category, row.tile_id,
                    row.post_date, row.image_chip, row.label_chip,
                ])

        logger.info("Wrote %s: %d chip pairs", out_csv, len(chip_rows))


# ──────────────────────────────────────────────────────────────────────
# 6. Scene processing worker (for multiprocessing)
# ──────────────────────────────────────────────────────────────────────

def _process_scene_worker(args_tuple: Tuple) -> Tuple[str, List[ChipPair], str]:
    """
    Worker function to process a single scene.
    Must be a top-level function for multiprocessing to pickle it.

    Returns:
        (scene_id, chip_pairs, status) where status is "success" or "failed"
    """
    (scene, processed_dir, labels_raw_dir, chips_dir, labels_dir,
     chip_size, overlap, min_valid_pixels, min_burn_pixels, overwrite,
     processing_base, scene_map) = args_tuple

    from src.data_preprocessing import process_scene_from_bands, process_scene_raster
    from src.tiling import tile_scene_pair

    scene_id = scene.scene_id

    try:
        if scene.post_date is None or scene.aoi_bounds is None:
            return scene_id, [], "no_date_or_aoi"

        # Step 1: Extract 6-band + cloud mask
        # Prefer pre-processed bands from sugarcane project
        bands_dir = None
        if processing_base is not None and scene_map is not None:
            bands_dir = resolve_bands_dir(scene_id, processing_base, scene_map)

        if bands_dir is not None:
            final_image, final_cloud = process_scene_from_bands(
                scene_id=scene_id,
                bands_dir=bands_dir,
                output_dir=Path(processed_dir),
                label_path=scene.label_path,
                tci_path=scene.post_tci,
                is_aoi_crop=scene.is_aoi_crop,
                chip_size=chip_size,
            )
        else:
            # Fallback to SAFE-based processing
            final_image, final_cloud = process_scene_raster(
                scene_id=scene_id,
                post_date=scene.post_date,
                aoi_bounds=tuple(scene.aoi_bounds),
                output_dir=Path(processed_dir),
                label_path=scene.label_path,
                tci_path=scene.post_tci,
                is_aoi_crop=scene.is_aoi_crop,
                chip_size=chip_size,
            )

        # Step 2: Rasterize label
        label_raw_path = Path(labels_raw_dir) / f"{scene_id}_label.tif"
        if not label_raw_path.exists() or overwrite:
            rasterize_label(
                vector_path=scene.label_path,
                reference_raster=final_image,
                cloud_mask_path=final_cloud,
                output_path=label_raw_path,
            )

        # Step 3: Chip
        scene_chip_pairs = tile_scene_pair(
            image_path=final_image,
            label_path=label_raw_path,
            chips_dir=Path(chips_dir),
            labels_dir=Path(labels_dir),
            scene_id=scene_id,
            chip_size=chip_size,
            overlap=overlap,
            min_valid_ratio=min_valid_pixels,
            min_burn_pixels=min_burn_pixels,
            tile_id="final",
        )

        if not scene_chip_pairs:
            return scene_id, [], "no_chips"

        return scene_id, scene_chip_pairs, "success"

    except Exception as exc:
        return scene_id, [], f"error: {exc}"


# ──────────────────────────────────────────────────────────────────────
# 7. Main pipeline
# ──────────────────────────────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace) -> None:
    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    processed_dir  = ensure_dir(output_dir / "processed")
    labels_raw_dir = ensure_dir(output_dir / "labels_raw")
    chips_dir      = ensure_dir(output_dir / "chips")
    labels_dir     = ensure_dir(output_dir / "labels")

    # ── Load bands map config ──
    bands_config_path = getattr(args, "bands_map_config", None)
    processing_base = None
    scene_map = None
    try:
        processing_base, scene_map = load_bands_map_config(bands_config_path)
        logger.info(
            "Using pre-processed bands: %d scene mappings, base=%s",
            len(scene_map), processing_base,
        )
    except FileNotFoundError as exc:
        logger.warning(
            "Bands map config not found (%s) — falling back to SAFE processing",
            exc,
        )

    # ── 1. Discover all scenes ──
    logger.info("=" * 60)
    logger.info("Step 1: Discovering scenes in %s", input_dir)
    scenes = discover_scenes(input_dir)
    if not scenes:
        logger.error("No scenes found. Check input_dir path.")
        sys.exit(1)

    # ── Manifests-only mode: skip processing, rebuild from disk ──
    if args.manifests_only:
        logger.info("--manifests_only: scanning existing chips on disk")
        chip_rows = _scan_existing_chips(chips_dir, labels_dir, scenes)
        if not chip_rows:
            logger.error("No chip pairs found on disk.")
            sys.exit(1)
        splits = split_chips(
            chip_rows,
            ratios=(args.train_ratio, args.val_ratio,
                    1.0 - args.train_ratio - args.val_ratio),
            seed=args.seed,
        )
        save_manifests(splits=splits, output_dir=output_dir)
        logger.info("=" * 60)
        logger.info("DONE (manifests only)")
        logger.info("  Total chip pairs : %d", len(chip_rows))
        logger.info("  Train chips      : %d", len(splits["train"]))
        logger.info("  Val   chips      : %d", len(splits["val"]))
        logger.info("  Test  chips      : %d", len(splits["test"]))
        logger.info("=" * 60)
        return

    # Filter to specific scenes if requested
    if args.scenes:
        before = len(scenes)
        scenes = [s for s in scenes if s.scene_id in args.scenes]
        logger.info("Filtered to %d/%d scenes: %s", len(scenes), before, args.scenes)
        if not scenes:
            logger.error("None of the requested scenes were found.")
            sys.exit(1)

    # Log mapping coverage
    if scene_map is not None:
        mapped = sum(1 for s in scenes if s.scene_id in scene_map)
        unmapped = [s.scene_id for s in scenes if s.scene_id not in scene_map]
        logger.info(
            "Bands map coverage: %d/%d scenes mapped", mapped, len(scenes),
        )
        if unmapped:
            logger.warning("Unmapped scenes (will use SAFE fallback): %s", unmapped)

    # ── 2. Per-scene extraction + rasterization (with multiprocessing) ──
    chip_map: Dict[str, List[ChipPair]] = {}
    failed_scenes: List[str] = []

    logger.info("=" * 60)
    logger.info("Step 2: Extracting bands, cloud masks, and labels")

    # Determine number of workers (default: CPU count, but can be overridden)
    num_workers = getattr(args, 'num_workers', multiprocessing.cpu_count())
    logger.info("Using %d workers for parallel processing", num_workers)

    # Prepare arguments for each scene
    scene_args = [
        (
            scene,
            str(processed_dir),
            str(labels_raw_dir),
            str(chips_dir),
            str(labels_dir),
            args.chip_size,
            args.overlap,
            args.min_valid_pixels,
            args.min_burn_pixels,
            args.overwrite,
            processing_base,
            scene_map,
        )
        for scene in scenes
    ]

    # Process scenes in parallel
    logger.info("Processing %d scenes in parallel...", len(scenes))

    with multiprocessing.Pool(processes=num_workers) as pool:
        results = pool.map(_process_scene_worker, scene_args)

    # Collect results
    for scene_id, chip_pairs, status in results:
        scene = next((s for s in scenes if s.scene_id == scene_id), None)
        if scene is None:
            continue

        if status.startswith("success") and chip_pairs:
            chip_map[scene_id] = chip_pairs
            logger.info(
                "Scene %s: %d chip pairs (status=%s)",
                scene_id, len(chip_pairs), status
            )
        else:
            failed_scenes.append(scene_id)
            logger.warning(
                "Scene %s failed: %s",
                scene_id, status
            )

    # ── 3. Build manifests ──
    # When --scenes filter is active, skip manifest rebuild (partial scene set).
    # Re-run without --scenes afterward to regenerate manifests with all chips.
    if args.scenes:
        total_chips = sum(len(v) for v in chip_map.values())
        logger.info("=" * 60)
        logger.info("DONE (partial run — manifests NOT regenerated)")
        logger.info("  Scenes requested   : %d", len(scenes))
        successful_scenes = [s for s in scenes if s.scene_id not in failed_scenes]
        logger.info("  Scenes processed   : %d", len(successful_scenes))
        logger.info("  Scenes failed      : %d  %s", len(failed_scenes), failed_scenes or "")
        logger.info("  Total chip pairs   : %d", total_chips)
        logger.info("  Run without --scenes to regenerate manifests.")
        logger.info("=" * 60)
        return

    logger.info("Step 3: Splitting chips into train/val/test (chip-level stratified)")

    successful_scenes = [s for s in scenes if s.scene_id not in failed_scenes]
    chip_rows = _flatten_chip_map(successful_scenes, chip_map)
    splits = split_chips(
        chip_rows,
        ratios=(args.train_ratio, args.val_ratio, 1.0 - args.train_ratio - args.val_ratio),
        seed=args.seed,
    )

    # ── 4. Write manifests ──
    logger.info("=" * 60)
    logger.info("Step 4: Writing manifests")

    save_manifests(splits=splits, output_dir=output_dir)

    # ── Summary ──
    total_chips = sum(len(v) for v in chip_map.values())
    logger.info("=" * 60)
    logger.info("DONE")
    logger.info("  Scenes discovered  : %d", len(scenes))
    logger.info("  Scenes processed   : %d", len(successful_scenes))
    logger.info("  Scenes failed      : %d  %s", len(failed_scenes), failed_scenes or "")
    logger.info("  Total chip pairs   : %d", total_chips)
    logger.info("  Train chips        : %d", len(splits["train"]))
    logger.info("  Val   chips        : %d", len(splits["val"]))
    logger.info("  Test  chips        : %d", len(splits["test"]))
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
    p.add_argument("--chip_size",        type=int,   default=256)
    p.add_argument("--overlap",          type=int,   default=0,
                   help="Overlap between chips in pixels (0 = no overlap)")
    p.add_argument("--min_valid_pixels", type=float, default=0.50,
                   help="Min fraction of non-NaN pixels to keep an image chip")
    p.add_argument("--min_burn_pixels",  type=int,   default=10,
                   help="Min number of burn pixels (value=1) to keep a label chip")
    p.add_argument("--train_ratio",      type=float, default=0.70)
    p.add_argument("--val_ratio",        type=float, default=0.15)
    p.add_argument("--seed",             type=int,   default=42)
    p.add_argument("--bands_map_config", type=str,   default=None,
                   help="Path to scene_to_bands_map.yaml (default: configs/scene_to_bands_map.yaml)")
    p.add_argument("--overwrite",        action="store_true",
                   help="Re-extract even if intermediate files already exist (disables cache)")
    p.add_argument("--verbose",          action="store_true")
    p.add_argument("--num_workers",      type=int,   default=None,
                   help="Number of parallel workers (default: CPU count)")
    p.add_argument("--scenes",           type=str,   nargs="+", default=None,
                   help="Process only these scene_id(s), skip the rest")
    p.add_argument("--manifests_only",   action="store_true",
                   help="Skip processing; rebuild manifests from existing chips on disk")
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
