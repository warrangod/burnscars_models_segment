"""
Smoke test: regenerate cloud mask for W2B-47PRT-Mar25 / T47PRT
using the rio_reproject fix. Outputs saved for manual inspection.
"""

import logging
import sys
from datetime import date
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data_preprocessing import (
    SceneInfo,
    Sentinel2ToPrithviConverter,
    retrieve_all_safe_candidates,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("smoke_test")

SCENE_DIR = Path("data/raw/change-detection/W2B/W2B-47PRT-Mar25")
TILE_ID = "T47PRT"
POST_DATE = date(2025, 3, 16)
PROCESSED_DIR = Path("data/processed")

REF_IMAGE = PROCESSED_DIR / "W2B_W2B-47PRT-Mar25_T47PRT_6bands_clip.tif"
OLD_CLOUD = PROCESSED_DIR / "W2B_W2B-47PRT-Mar25_T47PRT_cloud_mask.tif"
NEW_CLOUD = PROCESSED_DIR / "W2B_W2B-47PRT-Mar25_T47PRT_cloud_mask_NEW.tif"


def main():
    if not REF_IMAGE.exists():
        logger.error("Reference 6-band clip not found: %s", REF_IMAGE)
        sys.exit(1)

    with rasterio.open(REF_IMAGE) as ref:
        ref_shape = (ref.height, ref.width)
        ref_transform = ref.transform
        ref_crs = ref.crs

    logger.info("=== Reference 6-band clip ===")
    logger.info("  Shape: %s  CRS: %s  Res: (%.4f, %.4f)",
                ref_shape, ref_crs, ref_transform.a, -ref_transform.e)
    logger.info("  Bounds: %s", rasterio.open(REF_IMAGE).bounds)

    # Find SAFE
    candidates = retrieve_all_safe_candidates(TILE_ID, POST_DATE)
    if not candidates:
        logger.error("No SAFE candidates found")
        sys.exit(1)
    safe_path = candidates[0].path
    logger.info("Using SAFE: %s", safe_path.name)

    # Build SceneInfo
    label_path = sorted((SCENE_DIR / "label").glob("*.gpkg"))[0]
    post_tci = sorted((SCENE_DIR / "post").glob("*.tif"))[0]
    scene = SceneInfo(
        scene_id="W2B_W2B-47PRT-Mar25",
        category="W2B",
        pre_tci=Path(""),
        post_tci=post_tci,
        label_path=label_path,
        post_date=POST_DATE,
        aoi_bounds=None,
        is_aoi_crop=False,
    )

    # Run extract_cloud_mask (overwrites existing)
    converter = Sentinel2ToPrithviConverter(output_dir=PROCESSED_DIR)
    out_path = converter.extract_cloud_mask(
        safe_path, scene,
        tile_id=TILE_ID,
        ref_shape=ref_shape,
        ref_transform=ref_transform,
        ref_crs=ref_crs,
        label_path=label_path,
        overwrite=True,
    )

    # Rename to _NEW so old mask is not lost
    out_path.rename(NEW_CLOUD)
    logger.info("Saved NEW cloud mask: %s", NEW_CLOUD)

    # Print metadata for comparison
    with rasterio.open(NEW_CLOUD) as n:
        new_data = n.read(1)
        logger.info("=== NEW cloud mask ===")
        logger.info("  Shape: (%d, %d)  CRS: %s", n.height, n.width, n.crs)
        logger.info("  Transform: %s", n.transform)
        logger.info("  Bounds: %s", n.bounds)
        logger.info("  Res: (%.4f, %.4f)", n.transform.a, -n.transform.e)
        n_cloud = np.count_nonzero(new_data == 0)
        logger.info("  Cloud pixels: %d (%.2f%%)", n_cloud,
                     100.0 * n_cloud / new_data.size)

    logger.info("=== Files for inspection ===")
    logger.info("  6-band clip : %s", REF_IMAGE)
    logger.info("  OLD cloud   : %s", OLD_CLOUD)
    logger.info("  NEW cloud   : %s", NEW_CLOUD)


if __name__ == "__main__":
    main()
