"""
process_golden_survey.py
=========================
Process golden survey datasets into chips with proper 6-band Sentinel-2 imagery.

This script:
1. Reads golden survey datasets (shapefile labels)
2. Retrieves proper 6-band Sentinel-2 imagery using unified process_scene_raster()
3. Creates chips with proper band order (B02, B03, B04, B8A, B11, B12) and baseline correction
4. Rasterizes shapefile polygons to create int8 label chips (-1=cloud/nodata, 0=no burn, 1=burn)
5. Randomly selects a percentage of chips to add to the training dataset
6. Copies selected chips to data/chips and data/labels
7. Updates data/manifests with the new chips

Uses unified process_scene_raster() for:
- Automatic duplicate handling (best SAFE selection)
- Multi-tile merge
- Small AOI padding (general feature, enabled by default)
- Cloud mask extraction

Usage (via Makefile / Docker):
    python -m src.process_golden_survey \\
        --golden-dir data/golden-survey-datasets \\
        --sample-ratio 0.2
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from src.utils import ensure_dir, setup_logging
from src.data_preprocessing import (
    SceneInfo,
    process_scene_from_bands,
    process_scene_raster,
)
from src.dataset_preparation import (
    load_bands_map_config,
    resolve_bands_dir,
    rasterize_label,
)

log = logging.getLogger(__name__)

# Constants
CHIP_SIZE = 256
OVERLAP = 128


def extract_post_date_from_label(label_path: Path) -> date | None:
    """Extract post_date from golden survey label filename.

    Filename format: {name}_{pre_date}_{post_date}.shp
    Example: khonkaen1_20260127_20260204.shp
    Returns: date(2026, 2, 4) for post_date

    Use post_date for Sentinel-2 discovery because:
    - Post-burning date shows burn scars clearly
    - Pre-burning date is baseline (no burns visible)
    """
    stem = label_path.stem
    parts = stem.split('_')
    if len(parts) < 3:
        log.warning("Cannot parse date from label filename: %s", label_path.name)
        return None
    post_date_str = parts[-1]
    try:
        return datetime.strptime(post_date_str, "%Y%m%d").date()
    except ValueError as e:
        log.warning("Cannot parse post_date %s from %s: %s", post_date_str, label_path.name, e)
        return None


def create_chips_from_scene(
    image_path: Path,
    label_path: Path,
    scene_id: str,
    output_chips_dir: Path,
    output_labels_dir: Path,
    chip_size: int = CHIP_SIZE,
    overlap: int = OVERLAP,
) -> list[dict]:
    """Create chips from a scene.

    Note: Padding is already applied in process_scene_raster() for small AOIs.
    This function assumes image and label are already at least chip_size in dimensions.

    Returns:
        List of chip information dicts
    """
    ensure_dir(output_chips_dir)
    ensure_dir(output_labels_dir)

    chips_info = []
    stride = chip_size - overlap

    # Image and label should already be padded by process_scene_raster()
    # for small AOIs. Verify dimensions.
    with rasterio.open(image_path) as img_src, \
         rasterio.open(label_path) as label_src:

        img_width, img_height = img_src.width, img_src.height
        img_profile = img_src.profile.copy()

        # Calculate number of chips
        n_cols = (img_width - chip_size) // stride + 1
        n_rows = (img_height - chip_size) // stride + 1

        log.info("Creating %dx%d chips from %s", n_cols, n_rows, scene_id)

        for row in range(n_rows):
            for col in range(n_cols):
                # Calculate window position
                x_off = col * stride
                y_off = row * stride

                # Adjust for last chips
                if x_off + chip_size > img_width:
                    x_off = img_width - chip_size
                if y_off + chip_size > img_height:
                    y_off = img_height - chip_size

                window = Window(x_off, y_off, chip_size, chip_size)

                # Generate chip name
                chip_name = f"{scene_id}_r{row:03d}_c{col:03d}"
                chip_path = output_chips_dir / f"{chip_name}.tif"
                label_chip_path = output_labels_dir / f"{chip_name}.tif"

                # Skip if already exists
                if chip_path.exists() and label_chip_path.exists():
                    chips_info.append({
                        'chip_name': chip_name,
                        'image_chip': str(chip_path),
                        'label_chip': str(label_chip_path),
                        'scene_id': scene_id,
                    })
                    continue

                # Read and save image chip
                img_chip = img_src.read(window=window)
                chip_profile = img_profile.copy()
                chip_profile.update({
                    'height': chip_size,
                    'width': chip_size,
                    'transform': img_src.window_transform(window),
                })
                with rasterio.open(chip_path, 'w', **chip_profile) as dst:
                    dst.write(img_chip)

                # Read and save label chip
                label_chip = label_src.read(1, window=window)
                label_chip_profile = {
                    'driver': 'GTiff',
                    'height': chip_size,
                    'width': chip_size,
                    'count': 1,
                    'dtype': 'int8',
                    'crs': chip_profile['crs'],
                    'transform': chip_profile['transform'],
                    'nodata': -1,
                }
                with rasterio.open(label_chip_path, 'w', **label_chip_profile) as dst:
                    dst.write(label_chip.astype(np.int8), 1)

                chips_info.append({
                    'chip_name': chip_name,
                    'image_chip': str(chip_path),
                    'label_chip': str(label_chip_path),
                    'scene_id': scene_id,
                })

    return chips_info



def process_golden_survey_datasets(
    golden_dir: Path,
    temp_chips_dir: Path,
    temp_labels_dir: Path,
    processed_dir: Path,
    chip_size: int = CHIP_SIZE,
    overlap: int = OVERLAP,
    processing_base: Path | None = None,
    scene_map: dict | None = None,
) -> list[dict]:
    """Process all golden survey datasets into chips.

    Tries pre-processed bands first (via scene_to_bands_map.yaml),
    falls back to SAFE-based processing via process_scene_raster().

    Args:
        golden_dir: Directory containing golden survey datasets
        temp_chips_dir: Temporary directory for chip outputs
        temp_labels_dir: Temporary directory for label outputs
        processed_dir: Directory for final processed outputs (GOLDEN_*_final.tif)
        chip_size: Target chip size (default: 256)
        overlap: Overlap between chips (default: 128)
        processing_base: Base path for pre-processed bands (optional)
        scene_map: Scene-to-bands mapping dict (optional)

    Returns:
        List of chip information dicts
    """
    ensure_dir(temp_chips_dir)
    ensure_dir(temp_labels_dir)
    ensure_dir(processed_dir)

    all_chips_info = []

    # Find all golden survey directories
    scene_dirs = [d for d in golden_dir.iterdir() if d.is_dir()]

    log.info("Found %d golden survey datasets", len(scene_dirs))

    for scene_dir in scene_dirs:
        scene_id = scene_dir.name

        # Find shapefile
        shp_files = list((scene_dir / "label").glob("*.shp"))
        if not shp_files:
            log.warning("No shapefile found in %s/label", scene_dir)
            continue
        shp_path = shp_files[0]

        # Extract post_date from label filename
        post_date = extract_post_date_from_label(shp_path)
        if post_date is None:
            log.warning("Could not extract post_date from %s, skipping", scene_id)
            continue

        # Calculate AOI bounds from shapefile
        import geopandas as gpd
        aoi_gdf = gpd.read_file(shp_path)
        aoi_bounds = tuple(aoi_gdf.total_bounds)

        log.info("Processing %s: post_date=%s, bounds=%s", scene_id, post_date, aoi_bounds)

        # Try to find post TCI (optional, for reference only)
        post_dir = scene_dir / "post"
        post_tci = None
        if post_dir.exists():
            post_tci_files = list(post_dir.glob("*.tif"))
            if post_tci_files:
                post_tci = post_tci_files[0]

        try:
            golden_image = Path(processed_dir) / f"GOLDEN_{scene_id}_final.tif"
            golden_cloud = Path(processed_dir) / f"GOLDEN_{scene_id}_final_cloud.tif"

            # Try pre-processed bands first
            bands_dir = None
            if processing_base is not None and scene_map is not None:
                bands_dir = resolve_bands_dir(scene_id, processing_base, scene_map)

            if bands_dir is not None:
                log.info("  Using pre-processed bands from %s", bands_dir)
                final_image, final_cloud = process_scene_from_bands(
                    scene_id=f"GOLDEN_{scene_id}",
                    bands_dir=bands_dir,
                    output_dir=Path(processed_dir),
                    label_path=shp_path,
                    tci_path=post_tci,
                    is_aoi_crop=True,
                    chip_size=chip_size,
                )
            else:
                # Fallback to SAFE-based processing
                log.info("  Falling back to SAFE processing")
                final_image, final_cloud = process_scene_raster(
                    scene_id=scene_id,
                    post_date=post_date,
                    aoi_bounds=aoi_bounds,
                    output_dir=Path(processed_dir),
                    label_path=shp_path,
                    tci_path=post_tci or Path(""),
                    is_aoi_crop=True,
                    chip_size=chip_size,
                )
                # Rename with GOLDEN_ prefix
                shutil.move(str(final_image), str(golden_image))
                shutil.move(str(final_cloud), str(golden_cloud))

            # For SAFE fallback, files were moved to golden_image/golden_cloud
            # For bands path, process_scene_from_bands already named them correctly
            if bands_dir is None:
                final_image = golden_image
                final_cloud = golden_cloud

            # Rasterize label using the (possibly padded) final image as reference
            label_raster_path = Path(temp_labels_dir) / f"GOLDEN_{scene_id}_label.tif"
            rasterize_label(
                vector_path=shp_path,
                reference_raster=final_image,
                cloud_mask_path=final_cloud,
                output_path=label_raster_path,
            )

            # Create chips from the processed image
            chips = create_chips_from_scene(
                image_path=final_image,
                label_path=label_raster_path,
                scene_id=scene_id,
                output_chips_dir=temp_chips_dir,
                output_labels_dir=temp_labels_dir,
                chip_size=chip_size,
                overlap=overlap,
            )
            all_chips_info.extend(chips)
            log.info("  Created %d chips from %s", len(chips), scene_id)

        except Exception as e:
            log.error("Failed to process %s: %s", scene_id, e)
            continue

    return all_chips_info


def sample_and_add_chips(
    all_chips: list[dict],
    target_chips_dir: Path,
    target_labels_dir: Path,
    manifests_dir: Path,
    sample_ratio: float = 0.2,
    split_ratio: float = 0.8,
    seed: int = 42,
) -> None:
    """Sample chips and add to target directories and manifests."""
    random.seed(seed)

    # Sample chips
    n_samples = int(len(all_chips) * sample_ratio)
    sampled_chips = random.sample(all_chips, n_samples)

    log.info("Sampled %d out of %d chips (%.1f%%)",
             n_samples, len(all_chips), sample_ratio * 100)

    # Group by scene_id for stratified splitting
    scene_chips = {}
    for chip in sampled_chips:
        scene_id = chip['scene_id']
        if scene_id not in scene_chips:
            scene_chips[scene_id] = []
        scene_chips[scene_id].append(chip)

    # Split scenes
    scenes = list(scene_chips.keys())
    random.shuffle(scenes)
    split_idx = int(len(scenes) * split_ratio)
    train_scenes = set(scenes[:split_idx])
    val_scenes = set(scenes[split_idx:])

    # Ensure output directories exist
    ensure_dir(target_chips_dir)
    ensure_dir(target_labels_dir)

    # Read existing manifests
    train_rows = []
    val_rows = []
    existing_chips = set()

    train_csv = manifests_dir / "train.csv"
    val_csv = manifests_dir / "val.csv"

    if train_csv.exists():
        with open(train_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                train_rows.append(row)
                existing_chips.add(Path(row['image_chip']).stem)

    if val_csv.exists():
        with open(val_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                val_rows.append(row)
                existing_chips.add(Path(row['image_chip']).stem)

    # Copy chips and add to manifests
    new_train_count = 0
    new_val_count = 0
    skipped_count = 0

    for chip in tqdm(sampled_chips, desc="Copying chips to data/"):
        scene_id = chip['scene_id']
        chip_stem = chip['chip_name']

        # Skip if already exists
        if chip_stem in existing_chips:
            skipped_count += 1
            continue

        # Copy image chip
        src_path = Path(chip['image_chip'])
        dst_path = target_chips_dir / f"{chip_stem}.tif"
        shutil.copy2(src_path, dst_path)

        # Copy label chip
        src_label_path = Path(chip['label_chip'])
        dst_label_path = target_labels_dir / f"{chip_stem}.tif"
        shutil.copy2(src_label_path, dst_label_path)

        # Add to manifest row
        row = {
            'scene_id': scene_id,
            'category': 'GOLDEN',
            'tile_id': scene_id.split('_')[0].upper(),
            'post_date': scene_id.split('_')[1] if '_' in scene_id else '2026-02-04',
            'image_chip': str(dst_path),
            'label_chip': str(dst_label_path),
        }

        if scene_id in train_scenes:
            train_rows.append(row)
            new_train_count += 1
        else:
            val_rows.append(row)
            new_val_count += 1

    # Write updated manifests
    fieldnames = ['scene_id', 'category', 'tile_id', 'post_date', 'image_chip', 'label_chip']

    with open(train_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(train_rows)
    log.info("Updated train.csv: %d rows (+%d new)", len(train_rows), new_train_count)

    with open(val_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(val_rows)
    log.info("Updated val.csv: %d rows (+%d new)", len(val_rows), new_val_count)

    if skipped_count > 0:
        log.info("Skipped %d already existing chips", skipped_count)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process golden survey datasets with proper 6-band Sentinel-2 imagery",
    )
    parser.add_argument(
        "--golden-dir",
        type=Path,
        default=Path("data/golden-survey-datasets"),
        help="Directory containing golden survey datasets",
    )
    parser.add_argument(
        "--temp-chips-dir",
        type=Path,
        default=Path("data/chips_golden_temp"),
        help="Temporary directory for all generated chips",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for final processed outputs (GOLDEN_*_final.tif)",
    )
    parser.add_argument(
        "--target-chips-dir",
        type=Path,
        default=Path("data/chips"),
        help="Target directory for selected chips",
    )
    parser.add_argument(
        "--target-labels-dir",
        type=Path,
        default=Path("data/labels"),
        help="Target directory for selected labels",
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=Path("data/manifests"),
        help="Directory containing manifest CSVs",
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=0.2,
        help="Ratio of chips to sample (default: 0.2 = 20%%)",
    )
    parser.add_argument(
        "--split-ratio",
        type=float,
        default=0.8,
        help="Train/val split ratio (default: 0.8)",
    )
    parser.add_argument(
        "--chip-size",
        type=int,
        default=CHIP_SIZE,
        help=f"Chip size (default: {CHIP_SIZE})",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=OVERLAP,
        help=f"Overlap between chips (default: {OVERLAP})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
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

    if not args.golden_dir.exists():
        log.error("Golden survey directory not found: %s", args.golden_dir)
        return 1

    log.info("=" * 60)
    log.info("GOLDEN SURVEY DATASET PROCESSING")
    log.info("=" * 60)
    log.info("Golden directory: %s", args.golden_dir)
    log.info("Sample ratio: %.1f%%", args.sample_ratio * 100)
    log.info("Train/val split: %.2f", args.split_ratio)
    log.info("=" * 60)

    # Load bands map config for pre-processed bands
    processing_base = None
    scene_map = None
    try:
        processing_base, scene_map = load_bands_map_config()
        log.info("Loaded bands map: %d scenes, base=%s", len(scene_map), processing_base)
    except FileNotFoundError as exc:
        log.warning("Bands map config not found (%s) — will use SAFE processing", exc)

    # Step 1: Process all golden survey datasets into chips
    log.info("Step 1: Creating chips from golden survey datasets...")
    all_chips = process_golden_survey_datasets(
        golden_dir=args.golden_dir,
        temp_chips_dir=args.temp_chips_dir,
        temp_labels_dir=args.temp_chips_dir / "../labels_golden_temp",
        processed_dir=args.processed_dir,
        chip_size=args.chip_size,
        overlap=args.overlap,
        processing_base=processing_base,
        scene_map=scene_map,
    )

    if not all_chips:
        log.error("No chips were created")
        return 1

    log.info("Total chips created: %d", len(all_chips))

    # Step 2: Sample and add chips to target directories
    log.info("Step 2: Sampling %.1f%% chips and adding to data/...", args.sample_ratio * 100)
    sample_and_add_chips(
        all_chips=all_chips,
        target_chips_dir=args.target_chips_dir,
        target_labels_dir=args.target_labels_dir,
        manifests_dir=args.manifests_dir,
        sample_ratio=args.sample_ratio,
        split_ratio=args.split_ratio,
        seed=args.seed,
    )

    log.info("=" * 60)
    log.info("PROCESSING COMPLETE")
    log.info("=" * 60)
    log.info("Next steps:")
    log.info("  1. Run: make splits")
    log.info("  2. Run: make train")
    log.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
