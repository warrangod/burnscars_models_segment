"""
rename_to_final.py
==================
Standardize all final scene images to *_final_6bands.tif naming convention.

Rules:
- *_merged_6bands.tif      → *_final_6bands.tif (multi-tile scenes)
- *_dup_merged_6bands.tif  → *_final_6bands.tif (single-tile with duplicate SAFE)
- *_6bands_clip.tif        → *_final_6bands.tif (ONLY if single-tile, no merge exists)

The script checks if a clip is truly a final product or just an intermediate
file waiting to be merged.

Usage (inside Docker):
    python scripts/rename_to_final.py [--dry-run] [--processed-dir data/processed]
"""

from __future__ import annotations

import argparse
import logging
import re
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def extract_scene_id(filename: str) -> str:
    """
    Extract scene_id from filename.

    Examples:
        GW2B_scene_T47PRT_6bands_clip.tif → GW2B_scene_T47PRT
        GW2B_scene_6bands_clip.tif → GW2B_scene
        W2B_scene_T47PRT_T48PTB_merged_6bands.tif → W2B_scene_T47PRT_T48PTB
    """
    # Remove extensions and suffixes
    base = filename.replace(".tif", "")

    # Remove known suffixes
    for suffix in ["_6bands_clip", "_6bands_clip_reproj", "_merged_6bands",
                   "_dup_merged_6bands", "_merged_cloud", "_cloud_mask",
                   "_reproj"]:
        base = base.replace(suffix, "")

    return base


def scan_processed_directory(processed_dir: Path) -> dict:
    """
    Scan processed directory and categorize files by scene.

    Returns:
        dict: {scene_id: {"merged": Path, "dup_merged": Path, "clips": [Path], "reprojs": [Path]}}
    """
    scenes = defaultdict(lambda: {
        "merged": None,
        "dup_merged": None,
        "clips": [],
        "reprojs": [],
        "final": None,
    })

    # Find all relevant 6bands files
    for f in processed_dir.glob("*_6bands*.tif"):
        # Skip existing final files
        if "_final_6bands.tif" in f.name:
            scene_id = extract_scene_id(f.name)
            scenes[scene_id]["final"] = f
            continue

        # Categorize files
        if "_merged_6bands.tif" in f.name and "_dup_merged" not in f.name:
            scene_id = extract_scene_id(f.name)
            scenes[scene_id]["merged"] = f
        elif "_dup_merged_6bands.tif" in f.name:
            scene_id = extract_scene_id(f.name)
            scenes[scene_id]["dup_merged"] = f
        elif "_6bands_clip_reproj.tif" in f.name:
            scene_id = extract_scene_id(f.name)
            scenes[scene_id]["reprojs"].append(f)
        elif "_6bands_clip.tif" in f.name:
            scene_id = extract_scene_id(f.name)
            scenes[scene_id]["clips"].append(f)

    return scenes


def determine_final_product(scene_data: dict, scene_id: str) -> Path | None:
    """
    Determine which file is the final product for a scene.

    Priority:
    1. Existing *_final_6bands.tif (already renamed)
    2. *_merged_6bands.tif (multi-tile scenes)
    3. *_dup_merged_6bands.tif (single-tile with duplicate SAFE)
    4. *_6bands_clip.tif (ONLY if no merge exists = single-tile)
    """
    # Check if already has final
    if scene_data["final"]:
        return scene_data["final"]

    # Multi-tile: merged is final
    if scene_data["merged"]:
        return scene_data["merged"]

    # Single-tile with duplicates: dup_merged is final
    if scene_data["dup_merged"]:
        return scene_data["dup_merged"]

    # Single-tile: clip is final (ONLY if no merge exists)
    if scene_data["clips"]:
        # If there are clips but no merged/dup_merged, this is a single-tile scene
        # The clip(s) are the final product
        if len(scene_data["clips"]) == 1:
            return scene_data["clips"][0]
        else:
            # Multiple clips without merge? This is unusual - might be incomplete
            # Use the one without _reproj suffix
            for clip in scene_data["clips"]:
                if "_reproj" not in clip.stem:
                    return clip
            # If all have _reproj (shouldn't happen), return first
            return scene_data["clips"][0]

    return None


def is_intermediate_file(file_path: Path, scene_data: dict, scene_id: str) -> bool:
    """
    Check if a file is an intermediate file (not the final product).

    A file is intermediate if:
    - It's a *_6bands_clip_reproj.tif (used during merge)
    - It's a *_6bands_clip.tif but a *_merged_6bands.tif exists for the scene
    """
    # Reproj files are always intermediate
    if "_6bands_clip_reproj.tif" in file_path.name:
        return True

    # Clip files are intermediate if a merged file exists
    if "_6bands_clip.tif" in file_path.name:
        if scene_data["merged"]:
            return True

    return False


def rename_to_final(
    source: Path,
    processed_dir: Path,
    dry_run: bool = False,
) -> Path | None:
    """
    Rename a file to *_final_6bands.tif convention.

    Args:
        source: Original file path
        processed_dir: Directory containing the file
        dry_run: If True, only print what would be done

    Returns:
        New path if renamed, None if skipped
    """
    # Extract scene_id and build new name
    scene_id = extract_scene_id(source.name)
    new_name = f"{scene_id}_final_6bands.tif"
    target = processed_dir / new_name

    if target.exists():
        logger.warning("  Target already exists, skipping: %s", target)
        return None

    if dry_run:
        logger.info("  Would rename: %s → %s", source.name, new_name)
        return target
    else:
        source.rename(target)
        logger.info("  Renamed: %s → %s", source.name, new_name)
        return target


def main():
    parser = argparse.ArgumentParser(
        description="Rename all final scene images to *_final_6bands.tif convention"
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing processed 6-band GeoTIFF files"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without actually renaming"
    )
    args = parser.parse_args()

    if not args.processed_dir.exists():
        logger.error("Directory not found: %s", args.processed_dir)
        return 1

    # Scan directory
    logger.info("Scanning directory: %s", args.processed_dir)
    scenes = scan_processed_directory(args.processed_dir)

    # Analyze each scene
    final_products = []
    intermediate_files = []

    for scene_id, data in sorted(scenes.items()):
        final = determine_final_product(data, scene_id)
        if final:
            final_products.append((scene_id, final, data))
        else:
            logger.warning("Scene %s: No final product found", scene_id)

        # Identify intermediate files
        for file_type in ["clips", "reprojs"]:
            for f in data[file_type]:
                if is_intermediate_file(f, data, scene_id):
                    intermediate_files.append((scene_id, f))

    # Summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    logger.info("Total scenes found: %d", len(scenes))
    logger.info("Final products to rename: %d", len(final_products))
    logger.info("Intermediate files (will NOT be renamed): %d", len(intermediate_files))

    # List final products
    logger.info("")
    logger.info("Final Products (will be renamed to *_final_6bands.tif):")
    logger.info("-" * 70)
    for scene_id, final, data in sorted(final_products):
        file_type = (
            "merged" if "_merged_6bands.tif" in final.name else
            "dup_merged" if "_dup_merged_6bands.tif" in final.name else
            "clip (single-tile)"
        )
        logger.info("  %-50s %s", final.name, f"← {file_type}")

    # List intermediate files
    if intermediate_files:
        logger.info("")
        logger.info("Intermediate Files (will NOT be renamed):")
        logger.info("-" * 70)
        for scene_id, f in sorted(intermediate_files):
            file_type = "clip (reproj)" if "_reproj" in f.name else "clip (multi-tile)"
            logger.info("  %-50s %s", f.name, f"← {file_type}")

    # Perform renaming
    if not args.dry_run:
        logger.info("")
        logger.info("=" * 70)
        logger.info("RENAMING...")
        logger.info("=" * 70)

        for scene_id, final, data in final_products:
            rename_to_final(final, args.processed_dir, dry_run=False)
    else:
        logger.info("")
        logger.info("DRY-RUN mode: No files were renamed.")
        logger.info("Run again without --dry-run to perform renaming.")

    return 0


if __name__ == "__main__":
    exit(main())
