"""
tiling.py
=========
ImageTiler and LabelTiler — slice 6-band GeoTIFF and int8 label rasters
into matched 512×512 chip pairs for Prithvi fine-tuning.

Label convention (ibm-nasa-geospatial/hls_burn_scars):
    1  = burn scar
    0  = not burned
   -1  = missing data (cloud / shadow / instrument nodata)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────

@dataclass
class ChipPair:
    """A matched image + label chip pair."""
    scene_id: str
    row: int
    col: int
    image_path: Path
    label_path: Path
    burn_pixel_count: int
    valid_pixel_ratio: float
    tile_id: str = ""


@dataclass
class TilingStats:
    total_chips: int = 0
    saved_chips: int = 0
    skipped_low_valid: int = 0
    skipped_few_burn: int = 0
    skipped_all_missing: int = 0  # chips that are 100% -1 (no signal)


# ─────────────────────────────────────────────────
# Shared helper: generate grid windows
# ─────────────────────────────────────────────────

def _generate_windows(
    height: int,
    width: int,
    chip_size: int,
    overlap: int = 0,
) -> Iterator[Tuple[int, int, Window]]:
    """
    Yield (row_idx, col_idx, rasterio.Window) for a sliding grid.

    Args:
        height, width: full raster dimensions in pixels
        chip_size: output chip size in pixels (square)
        overlap: overlap between adjacent chips in pixels
    """
    step = chip_size - overlap
    r = 0
    row_idx = 0
    while r < height:
        c = 0
        col_idx = 0
        while c < width:
            actual_h = min(chip_size, height - r)
            actual_w = min(chip_size, width - c)
            yield row_idx, col_idx, Window(c, r, actual_w, actual_h)
            c += step
            col_idx += 1
        r += step
        row_idx += 1


# ─────────────────────────────────────────────────
# ImageTiler
# ─────────────────────────────────────────────────

class ImageTiler:
    """
    Slice a 6-band float32 GeoTIFF into 512×512 chips.

    Chips that have fewer than `min_valid_ratio` non-NaN pixels
    (across ALL bands) are discarded.
    """

    def __init__(
        self,
        chip_size: int = 512,
        overlap: int = 0,
        min_valid_ratio: float = 0.50,
        pad_value: float = float("nan"),
    ):
        self.chip_size = chip_size
        self.overlap = overlap
        self.min_valid_ratio = min_valid_ratio
        self.pad_value = pad_value

    def tile(
        self,
        image_path: Path,
        output_dir: Path,
        scene_id: str,
    ) -> List[Tuple[int, int, Path, float]]:
        """
        Tile image_path into chip files under output_dir.

        Returns:
            List of (row_idx, col_idx, chip_path, valid_ratio) for chips
            that passed the validity filter.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        accepted: List[Tuple[int, int, Path, float]] = []

        with rasterio.open(image_path) as src:
            height = src.height
            width = src.width
            n_bands = src.count
            total_pixels = self.chip_size * self.chip_size * n_bands

            for row_idx, col_idx, win in _generate_windows(
                height, width, self.chip_size, self.overlap
            ):
                chip = self._read_padded(src, win, n_bands)
                valid_ratio = float(np.sum(~np.isnan(chip))) / total_pixels

                if valid_ratio < self.min_valid_ratio:
                    logger.debug(
                        "Skip image chip r%03d_c%03d: valid=%.2f%%",
                        row_idx, col_idx, valid_ratio * 100,
                    )
                    continue

                chip_path = output_dir / f"{scene_id}_r{row_idx:03d}_c{col_idx:03d}.tif"
                self._write_chip(chip, chip_path, src, win)
                accepted.append((row_idx, col_idx, chip_path, valid_ratio))

        logger.info(
            "ImageTiler: scene=%s  accepted=%d", scene_id, len(accepted)
        )
        return accepted

    def _read_padded(
        self,
        src: rasterio.DatasetReader,
        win: Window,
        n_bands: int,
    ) -> np.ndarray:
        """Read a window, padding to chip_size if near edge."""
        data = src.read(window=win)           # (bands, h, w)
        _, h, w = data.shape
        if h < self.chip_size or w < self.chip_size:
            padded = np.full(
                (n_bands, self.chip_size, self.chip_size),
                self.pad_value,
                dtype=np.float32,
            )
            padded[:, :h, :w] = data.astype(np.float32)
            return padded
        return data.astype(np.float32)

    def _write_chip(
        self,
        chip: np.ndarray,
        chip_path: Path,
        src: rasterio.DatasetReader,
        win: Window,
    ) -> None:
        transform = src.window_transform(win)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            height=self.chip_size,
            width=self.chip_size,
            count=chip.shape[0],
            dtype="float32",
            nodata=float("nan"),
            transform=transform,
            compress="lzw",
            predictor=3,
        )
        with rasterio.open(chip_path, "w", **profile) as dst:
            dst.write(chip)


# ─────────────────────────────────────────────────
# LabelTiler
# ─────────────────────────────────────────────────

class LabelTiler:
    """
    Slice an int8 label GeoTIFF ({-1, 0, 1}) into 512×512 chips.

    Chips are discarded if:
      - fewer than `min_burn_pixels` pixels with value == 1 (burn), OR
      - ALL pixels are -1 (entire chip is missing data, no signal)
    """

    def __init__(
        self,
        chip_size: int = 512,
        overlap: int = 0,
        min_burn_pixels: int = 10,
    ):
        self.chip_size = chip_size
        self.overlap = overlap
        self.min_burn_pixels = min_burn_pixels

    def tile(
        self,
        label_path: Path,
        accepted_positions: List[Tuple[int, int]],
        output_dir: Path,
        scene_id: str,
    ) -> List[Tuple[int, int, Path, int]]:
        """
        Tile label_path, but ONLY at (row_idx, col_idx) positions already
        accepted by ImageTiler (matched-pair constraint).

        Returns:
            List of (row_idx, col_idx, chip_path, burn_count) for chips
            that passed the burn-pixel filter.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        accepted_set = {(r, c) for r, c in accepted_positions}
        accepted: List[Tuple[int, int, Path, int]] = []

        with rasterio.open(label_path) as src:
            height = src.height
            width = src.width

            for row_idx, col_idx, win in _generate_windows(
                height, width, self.chip_size, self.overlap
            ):
                if (row_idx, col_idx) not in accepted_set:
                    continue

                chip = self._read_padded(src, win)   # int8 (chip_size, chip_size)
                burn_count = int(np.sum(chip == 1))
                all_missing = bool(np.all(chip == -1))

                if burn_count < self.min_burn_pixels:
                    logger.debug(
                        "Skip label chip r%03d_c%03d: burn_px=%d",
                        row_idx, col_idx, burn_count,
                    )
                    continue

                if all_missing:
                    logger.debug(
                        "Skip label chip r%03d_c%03d: 100%% missing data",
                        row_idx, col_idx,
                    )
                    continue

                chip_path = output_dir / f"{scene_id}_r{row_idx:03d}_c{col_idx:03d}.tif"
                self._write_chip(chip, chip_path, src, win)
                accepted.append((row_idx, col_idx, chip_path, burn_count))

        logger.info(
            "LabelTiler: scene=%s  accepted=%d", scene_id, len(accepted)
        )
        return accepted

    def _read_padded(
        self,
        src: rasterio.DatasetReader,
        win: Window,
    ) -> np.ndarray:
        """Read window as int8, pad edges with -1 (missing data)."""
        data = src.read(1, window=win)       # (h, w)
        h, w = data.shape
        if h < self.chip_size or w < self.chip_size:
            padded = np.full(
                (self.chip_size, self.chip_size),
                -1,
                dtype=np.int8,
            )
            padded[:h, :w] = data.astype(np.int8)
            return padded
        return data.astype(np.int8)

    def _write_chip(
        self,
        chip: np.ndarray,
        chip_path: Path,
        src: rasterio.DatasetReader,
        win: Window,
    ) -> None:
        transform = src.window_transform(win)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            height=self.chip_size,
            width=self.chip_size,
            count=1,
            dtype="int8",
            nodata=-1,
            transform=transform,
            compress="lzw",
            predictor=2,    # horizontal differencing for integer data
        )
        with rasterio.open(chip_path, "w", **profile) as dst:
            dst.write(chip[np.newaxis, :, :])


# ─────────────────────────────────────────────────
# Matched-pair tiling helper
# ─────────────────────────────────────────────────

def tile_scene_pair(
    image_path: Path,
    label_path: Path,
    chips_dir: Path,
    labels_dir: Path,
    scene_id: str,
    chip_size: int = 512,
    overlap: int = 0,
    min_valid_ratio: float = 0.50,
    min_burn_pixels: int = 10,
    tile_id: str = "",
) -> List[ChipPair]:
    """
    Tile one (image, label) pair into matched 512×512 chips.

    Steps:
      1. ImageTiler produces image chips that pass valid-pixel filter.
      2. LabelTiler produces label chips ONLY at positions accepted in step 1,
         further filtered by burn-pixel count.
      3. Return the intersection: only pairs where BOTH chips were accepted.

    Returns:
        List of ChipPair (scene_id, row, col, image_path, label_path, ...)
    """
    img_tiler = ImageTiler(chip_size, overlap, min_valid_ratio)
    lbl_tiler = LabelTiler(chip_size, overlap, min_burn_pixels)

    # Step 1: tile image
    img_accepted = img_tiler.tile(image_path, chips_dir, scene_id)
    img_positions = [(r, c) for r, c, _, _ in img_accepted]

    if not img_positions:
        logger.warning("No valid image chips for scene %s", scene_id)
        return []

    # Step 2: tile labels (only at image-accepted positions)
    lbl_accepted = lbl_tiler.tile(label_path, img_positions, labels_dir, scene_id)
    lbl_map = {(r, c): (path, burn) for r, c, path, burn in lbl_accepted}

    # Step 3: intersect
    pairs: List[ChipPair] = []
    img_map = {(r, c): (path, ratio) for r, c, path, ratio in img_accepted}

    for (r, c), (lbl_path, burn) in lbl_map.items():
        if (r, c) not in img_map:
            continue
        img_chip_path, valid_ratio = img_map[(r, c)]
        pairs.append(
            ChipPair(
                scene_id=scene_id,
                row=r,
                col=c,
                image_path=img_chip_path,
                label_path=lbl_path,
                burn_pixel_count=burn,
                valid_pixel_ratio=valid_ratio,
                tile_id=tile_id,
            )
        )

    logger.info(
        "tile_scene_pair: scene=%s  pairs=%d  (img_ok=%d, lbl_ok=%d)",
        scene_id, len(pairs), len(img_accepted), len(lbl_accepted),
    )
    return pairs
