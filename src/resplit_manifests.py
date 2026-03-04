"""
resplit_manifests.py
====================
Re-split existing manifests from scene-level to chip-level stratified split.

Reads all existing train/val/test CSV manifests, pools all chips together,
then re-splits at the chip level with category stratification.

Usage (via Makefile / Docker):
    python -m src.resplit_manifests [--manifest-dir data/manifests]
        [--train-ratio 0.70] [--val-ratio 0.15] [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from src.utils import setup_logging

log = logging.getLogger(__name__)

MANIFEST_DIR = Path("data/manifests")
HEADER = ["scene_id", "category", "tile_id", "post_date", "image_chip", "label_chip"]


@dataclass
class ChipRow:
    """Flat representation of one chip for splitting and manifest writing."""
    scene_id: str
    category: str
    tile_id: str
    post_date: str
    image_chip: str
    label_chip: str


def load_all_manifests(manifest_dir: Path) -> list[ChipRow]:
    """Load all chips from train/val/test CSV manifests into a single pool."""
    all_rows: list[ChipRow] = []

    for split in ("train", "val", "test"):
        csv_path = manifest_dir / f"{split}.csv"
        if not csv_path.exists():
            log.warning("Manifest not found: %s — skipping", csv_path)
            continue

        count = 0
        with open(csv_path, newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                all_rows.append(ChipRow(
                    scene_id=row["scene_id"],
                    category=row["category"],
                    tile_id=row["tile_id"],
                    post_date=row["post_date"],
                    image_chip=row["image_chip"],
                    label_chip=row["label_chip"],
                ))
                count += 1
        log.info("Loaded %s: %d chips", csv_path, count)

    return all_rows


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

    log.info(
        "Chip-level split: train=%d  val=%d  test=%d  (total=%d)",
        len(train), len(val), len(test), len(chip_rows),
    )
    for cat in sorted(by_cat):
        t = sum(1 for r in train if r.category == cat)
        v = sum(1 for r in val if r.category == cat)
        e = sum(1 for r in test if r.category == cat)
        log.info("  %s: train=%d  val=%d  test=%d", cat, t, v, e)

    return {"train": train, "val": val, "test": test}


def save_manifests(
    splits: Dict[str, List[ChipRow]],
    output_dir: Path,
) -> None:
    """Write train/val/test CSV manifests."""
    manifests_dir = output_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    for split_name, chip_rows in splits.items():
        out_csv = manifests_dir / f"{split_name}.csv"

        with open(out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            for row in chip_rows:
                writer.writerow([
                    row.scene_id, row.category, row.tile_id,
                    row.post_date, row.image_chip, row.label_chip,
                ])

        log.info("Wrote %s: %d chip pairs", out_csv, len(chip_rows))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-split manifests: chip-level stratified by category",
    )
    parser.add_argument(
        "--manifest-dir", type=Path, default=MANIFEST_DIR,
        help="Directory containing existing CSV manifests",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    if test_ratio < 0:
        log.error("train_ratio + val_ratio > 1.0")
        return 1

    # Load all chips from existing manifests
    all_rows = load_all_manifests(args.manifest_dir)
    if not all_rows:
        log.error("No chips found in manifests")
        return 1

    log.info("Total chips pooled: %d", len(all_rows))

    # Category distribution
    by_cat: dict[str, int] = defaultdict(int)
    for row in all_rows:
        by_cat[row.category] += 1
    for cat, count in sorted(by_cat.items()):
        log.info("  %s: %d chips", cat, count)

    # Re-split at chip level
    splits = split_chips(
        all_rows,
        ratios=(args.train_ratio, args.val_ratio, test_ratio),
        seed=args.seed,
    )

    # Backup existing manifests
    backup_dir = args.manifest_dir / "backup_scene_level"
    backup_dir.mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        src = args.manifest_dir / f"{split}.csv"
        if src.exists():
            dst = backup_dir / f"{split}.csv"
            dst.write_text(src.read_text())
            log.info("Backed up %s → %s", src, dst)

    # Write new manifests
    save_manifests(splits=splits, output_dir=args.manifest_dir.parent)

    log.info("Re-split complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
