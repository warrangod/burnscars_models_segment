"""dry_run.py — discover scenes and check SAFE availability (no extraction)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset_preparation import discover_scenes
from data_preprocessing import find_safe_directory

scenes = discover_scenes(Path("data/raw/change-detection"))
print(f"Total scenes discovered: {len(scenes)}\n")

for s in scenes:
    if s.tile_id and s.post_date:
        safe = find_safe_directory(s.tile_id, s.post_date)
        status = "✅" if safe else "❌ no SAFE"
    else:
        safe = None
        status = "⚠️  Pattern C (no tile_id)"

    print(
        f"  {status:25s} [{s.category:8s}] "
        f"{s.scene_id[:52]:52s}  tile={s.tile_id or 'NONE':8s}  date={s.post_date}"
    )

total_ok  = sum(1 for s in scenes if s.tile_id and s.post_date)
total_c   = sum(1 for s in scenes if not s.tile_id)
print(f"\nWith tile+date (can lookup SAFE): {total_ok}")
print(f"Pattern C (place-name, no tile):  {total_c}")
