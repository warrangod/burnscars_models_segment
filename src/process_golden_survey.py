"""
process_golden_survey.py
=========================
Process golden survey datasets into chips with proper 6-band Sentinel-2 imagery.

This script:
1. Reads golden survey datasets (shapefile labels)
2. Retrieves proper 6-band Sentinel-2 imagery using Sentinel2ToPrithviConverter
3. Creates chips with proper band order (B02, B03, B04, B08, B11, B12) and baseline correction
4. Rasterizes shapefile polygons to create int8 label chips (-1=cloud/nodata, 0=no burn, 1=burn)
5. Randomly selects a percentage of chips to add to the training dataset
6. Copies selected chips to data/chips and data/labels
7. Updates data/manifests with the new chips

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
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from src.utils import ensure_dir, setup_logging
from src.data_preprocessing import (
    Sentinel2ToPrithviConverter,
    SceneInfo,
    calculate_aoi_and_date,
    get_tiles_from_aoi,
    retrieve_all_safe_candidates,
)
from src.dataset_preparation import rasterize_label

log = logging.getLogger(__name__)

# Constants
CHIP_SIZE = 256
OVERLAP = 128


def pad_raster_to_min_size(
    raster_path: Path,
    min_width: int,
    min_height: int,
    output_path: Path | None = None,
) -> Path:
    """Pad a raster with nodata to reach minimum size.

    For 6-band images: uses np.nan as nodata
    For label masks: uses -1 as nodata

    Args:
        raster_path: Path to input raster
        min_width: Minimum width in pixels
        min_height: Minimum height in pixels
        output_path: Optional output path (default: overwrites input)

    Returns:
        Path to padded raster
    """
    with rasterio.open(raster_path) as src:
        data = src.read()
        profile = src.profile.copy()
        src_width = src.width
        src_height = src.height
        src_transform = src.transform

    # Check if padding is needed
    if src_width >= min_width and src_height >= min_height:
        return raster_path

    # Calculate padding
    pad_width = max(0, min_width - src_width)
    pad_height = max(0, min_height - src_height)

    # Distribute padding on both sides (centered)
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top

    # Determine nodata value based on dtype
    if profile['count'] == 1:
        # Label mask - use -1
        nodata_value = -1
        fill_value = -1
    else:
        # 6-band image - use NaN
        nodata_value = np.nan
        fill_value = np.nan

    # Pad data
    padded_data = np.full(
        (profile['count'], min_height, min_width),
        fill_value,
        dtype=data.dtype,
    )

    # Place original data in center
    padded_data[
        :,
        pad_top:pad_top + src_height,
        pad_left:pad_left + src_width,
    ] = data

    # Update transform for padded image
    # The new origin is shifted by (pad_left * pixel_width, pad_top * pixel_height)
    from rasterio.transform import Affine
    pixel_width = src_transform.a
    pixel_height = src_transform.e
    origin_x = src_transform.c - pad_left * pixel_width
    origin_y = src_transform.f - pad_top * pixel_height
    new_transform = Affine.translation(origin_x, origin_y) * Affine.scale(pixel_width, pixel_height)

    # Update profile
    profile.update(
        width=min_width,
        height=min_height,
        transform=new_transform,
        nodata=nodata_value,
    )

    # Write padded raster
    if output_path is None:
        output_path = raster_path.with_stem(f"{raster_path.stem}_padded")

    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(padded_data)

    log.info("Padded %s: %dx%d -> %dx%d (padded: L=%d R=%d T=%d B=%d)",
             raster_path.name, src_width, src_height, min_width, min_height,
             pad_left, pad_right, pad_top, pad_bottom)

    return output_path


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

    Returns:
        List of chip information dicts
    """
    ensure_dir(output_chips_dir)
    ensure_dir(output_labels_dir)

    chips_info = []
    stride = chip_size - overlap

    # Pad image and label if they are smaller than chip_size
    with rasterio.open(image_path) as img_src:
        img_width, img_height = img_src.width, img_src.height

    padded_image = image_path
    padded_label = label_path

    if img_width < chip_size or img_height < chip_size:
        log.info("Scene %s is smaller than chip size (%dx%d < %dx%d), padding...",
                 scene_id, img_width, img_height, chip_size, chip_size)
        padded_image = pad_raster_to_min_size(image_path, chip_size, chip_size)
        padded_label = pad_raster_to_min_size(label_path, chip_size, chip_size)

    with rasterio.open(padded_image) as img_src, \
         rasterio.open(padded_label) as label_src:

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



def _ensure_same_crs(paths: list[Path], resampling) -> list[Path]:
    """Reproject rasters so all share the CRS of the first file."""
    if len(paths) <= 1:
        return list(paths)
    
    import rasterio
    from rasterio.enums import Resampling
    
    with rasterio.open(paths[0]) as src:
        target_crs = src.crs
    
    result: list[Path] = [paths[0]]
    for p in paths[1:]:
        with rasterio.open(p) as src:
            src_crs = src.crs
        if src_crs == target_crs:
            result.append(p)
        else:
            import numpy as np
            from rasterio.warp import calculate_default_transform, reproject
            
            reproj_path = p.parent / f"{p.stem}_reproj{p.suffix}"
            with rasterio.open(p) as src:
                transform, width, height = calculate_default_transform(
                    src.crs, target_crs, src.width, src.height, *src.bounds,
                )
                profile = src.profile.copy()
                profile.update(
                    crs=target_crs,
                    transform=transform,
                    width=width,
                    height=height,
                    compress="lzw",
                )
                with rasterio.open(reproj_path, 'w', **profile) as dst:
                    for i in range(1, src.count + 1):
                        reproject(
                            source=rasterio.band(src, i),
                            destination=rasterio.band(dst, i),
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=transform,
                            dst_crs=target_crs,
                            resampling=resampling,
                        )
            result.append(reproj_path)
    return result


def process_golden_survey_datasets(
    golden_dir: Path,
    temp_chips_dir: Path,
    temp_labels_dir: Path,
    chip_size: int = CHIP_SIZE,
    overlap: int = OVERLAP,
) -> list[dict]:
    """Process all golden survey datasets into chips.

    Uses Sentinel2ToPrithviConverter to extract proper 6-band Sentinel-2 imagery
    with correct band order (B02, B03, B04, B08, B11, B12) and baseline correction.
    """
    ensure_dir(temp_chips_dir)
    ensure_dir(temp_labels_dir)

    all_chips_info = []
    temp_images_dir = temp_chips_dir / "../images_golden_temp"
    ensure_dir(temp_images_dir)

    # Initialize converter with output directory
    converter = Sentinel2ToPrithviConverter(output_dir=Path(temp_images_dir))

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

        # Try to find post TCI for date extraction
        post_dir = scene_dir / "post"
        post_tci = None
        if post_dir.exists():
            post_tci_files = list(post_dir.glob("*.tif"))
            if post_tci_files:
                post_tci = post_tci_files[0]

        # Calculate AOI and post_date using the helper function
        aoi_gdf, post_date = calculate_aoi_and_date(scene_dir, shp_path, post_tci or Path(""))

        if post_date is None:
            log.warning("Could not extract date from %s, skipping", scene_id)
            continue

        # Get MGRS tiles from AOI
        tiles = get_tiles_from_aoi(aoi_gdf)
        if not tiles:
            log.warning("No MGRS tiles found for %s, skipping", scene_id)
            continue

        log.info("Processing %s: post_date=%s, tiles=%s", scene_id, post_date, tiles)

        # Find best SAFE candidates for each tile
        valid_images = []
        valid_cloud_masks = []
        valid_tile_ids = []

        for tile_id in tiles:
            candidates = retrieve_all_safe_candidates(
                tile_id=tile_id,
                target_date=post_date,
                date_tolerance_days=3,
            )

            if not candidates:
                log.info("No SAFE candidates found for tile %s", tile_id)
                continue

            # Use the best candidate (highest quality score)
            best_candidate = candidates[0]
            log.info("Using SAFE: %s (score=%.1f)", best_candidate.path.name, best_candidate.quality_score)

            # Create a SceneInfo for the converter
            scene_info = SceneInfo(
                scene_id=scene_id,
                category="GOLDEN",
                pre_tci=Path(""),
                post_tci=post_tci or Path(""),
                label_path=shp_path,
                post_date=post_date,
                aoi_bounds=aoi_gdf.total_bounds if aoi_gdf is not None else None,
                is_aoi_crop=True,  # Golden survey data are AOI crops
            )

            try:
                # Extract 6 bands with proper baseline correction
                image_path = converter.extract_6bands(
                    safe_path=best_candidate.path,
                    scene=scene_info,
                    tile_id=tile_id,
                    label_path=shp_path,
                    overwrite=False,
                )

                # Check for all-nodata
                with rasterio.open(image_path) as src:
                    data = src.read()
                if np.all(np.isnan(data) | (data == 0)):
                    log.warning("Extracted image is all nodata, skipping tile %s", tile_id)
                    continue

                # Get reference shape, transform, CRS from extracted image
                with rasterio.open(image_path) as ref:
                    ref_shape = (ref.height, ref.width)
                    ref_transform = ref.transform
                    ref_crs = ref.crs

                # Extract cloud mask
                cloud_mask_path = converter.extract_cloud_mask(
                    safe_path=best_candidate.path,
                    scene=scene_info,
                    tile_id=tile_id,
                    ref_shape=ref_shape,
                    ref_transform=ref_transform,
                    ref_crs=ref_crs,
                    label_path=shp_path,
                    overwrite=False,
                )

                valid_images.append(image_path)
                valid_cloud_masks.append(cloud_mask_path)
                valid_tile_ids.append(tile_id)

            except Exception as e:
                log.error("Failed to extract bands for tile %s: %s", tile_id, e)
                continue

        if not valid_images:
            log.warning("No valid images extracted for %s, skipping", scene_id)
            continue

        # Merge multi-tile results if needed
        if len(valid_images) == 1:
            merged_image = valid_images[0]
            merged_cloud = valid_cloud_masks[0]
            merged_tile_id = valid_tile_ids[0]
        else:
            from rasterio.merge import merge as rio_merge
            from rasterio.enums import Resampling
            # Ensure all images have the same CRS before merging
            valid_images = _ensure_same_crs(valid_images, Resampling.bilinear)
            valid_cloud_masks = _ensure_same_crs(valid_cloud_masks, Resampling.nearest)
            # Merge images
            datasets = [rasterio.open(p) for p in valid_images]
            try:
                merged_image_path = temp_images_dir / f"{scene_id}_merged_6bands.tif"
                profile = datasets[0].profile.copy()
                merged, merged_transform = rio_merge(datasets, nodata=np.nan)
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
            with rasterio.open(merged_image_path, 'w', **profile) as dst:
                dst.write(merged)
            merged_image = merged_image_path

            # Merge cloud masks (use max so any valid pixel stays valid)
            cloud_datasets = [rasterio.open(p) for p in valid_cloud_masks]
            try:
                merged_cloud_path = temp_images_dir / f"{scene_id}_merged_cloud.tif"
                profile = cloud_datasets[0].profile.copy()
                merged_cloud, merged_transform = rio_merge(
                    cloud_datasets, nodata=0, method="max"
                )
            finally:
                for ds in cloud_datasets:
                    ds.close()

            profile.update(
                height=merged_cloud.shape[1],
                width=merged_cloud.shape[2],
                transform=merged_transform,
                count=merged_cloud.shape[0],
                compress="lzw",
            )
            with rasterio.open(merged_cloud_path, 'w', **profile) as dst:
                dst.write(merged_cloud)
            merged_cloud = merged_cloud_path

            merged_tile_id = "+".join(valid_tile_ids)

        log.info("Using merged image from tile(s): %s", merged_tile_id)

        # Rasterize shapefile using the proper label rasterization function
        # This produces int8 labels with: 1=burn, 0=no burn, -1=cloud/nodata
        label_raster_path = temp_labels_dir / f"{scene_id}_label.tif"
        try:
            rasterize_label(
                vector_path=shp_path,
                reference_raster=merged_image,
                cloud_mask_path=merged_cloud,
                output_path=label_raster_path,
            )
        except Exception as e:
            log.error("Failed to rasterize %s: %s", scene_id, e)
            continue

        # Create chips
        try:
            chips = create_chips_from_scene(
                image_path=merged_image,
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
            log.error("Failed to create chips from %s: %s", scene_id, e)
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

    # Step 1: Process all golden survey datasets into chips
    log.info("Step 1: Creating chips from golden survey datasets...")
    all_chips = process_golden_survey_datasets(
        golden_dir=args.golden_dir,
        temp_chips_dir=args.temp_chips_dir,
        temp_labels_dir=args.temp_chips_dir / "../labels_golden_temp",
        chip_size=args.chip_size,
        overlap=args.overlap,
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
