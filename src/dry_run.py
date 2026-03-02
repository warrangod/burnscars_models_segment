"""dry_run.py — discover scenes and check SAFE availability (no extraction)."""
import sys
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).parent))
from dataset_preparation import discover_scenes
from data_preprocessing import (
    fallback_retrieve_sentinel2_local,
    get_tiles_from_aoi,
)

scenes = discover_scenes(Path("data/raw/change-detection"))
print(f"Total scenes discovered: {len(scenes)}\n")

total_ok = 0
total_no_aoi = 0
total_no_safe = 0

for s in scenes:
    if s.post_date is None or s.aoi_bounds is None:
        print(
            f"  {'⚠️  no AOI/date':25s} [{s.category:8s}] "
            f"{s.scene_id[:52]:52s}  date={s.post_date}"
        )
        total_no_aoi += 1
        continue

    aoi_gdf = gpd.GeoDataFrame(
        {"geometry": [box(*s.aoi_bounds)]}, crs="EPSG:4326",
    )
    tiles = get_tiles_from_aoi(aoi_gdf)

    if not tiles:
        print(
            f"  {'⚠️  no tiles':25s} [{s.category:8s}] "
            f"{s.scene_id[:52]:52s}  date={s.post_date}"
        )
        total_no_aoi += 1
        continue

    for tile_id in tiles:
        safe = fallback_retrieve_sentinel2_local(tile_id, s.post_date)
        if safe:
            status = "OK"
            total_ok += 1
        else:
            status = "no SAFE"
            total_no_safe += 1

        print(
            f"  {status:25s} [{s.category:8s}] "
            f"{s.scene_id[:52]:52s}  tile={tile_id:8s}  date={s.post_date}"
        )

print(f"\nSAFE found:              {total_ok}")
print(f"SAFE not found:          {total_no_safe}")
print(f"No AOI / no tiles:       {total_no_aoi}")
