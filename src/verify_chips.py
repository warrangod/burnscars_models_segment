"""verify_chips.py — Plot chip RGB/NDVI vs label for visual QA."""
import argparse
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio


def load_chip_rgb(path: Path) -> np.ndarray:
    """Load 6-band chip and return pseudo-RGB (B04, B03, B02) = bands 3,2,1."""
    with rasterio.open(path) as src:
        r = src.read(3)  # B04 Red
        g = src.read(2)  # B03 Green
        b = src.read(1)  # B02 Blue
    rgb = np.stack([r, g, b], axis=-1)
    # Clip to [0, 0.3] reflectance and scale to [0, 1] for display
    rgb = np.clip(rgb, 0, 0.3) / 0.3
    rgb = np.where(np.isnan(rgb), 0, rgb)
    return rgb


def load_chip_ndvi(path: Path) -> np.ndarray:
    """Load 6-band chip and compute NDVI from NIR (B8A) and Red (B04)."""
    with rasterio.open(path) as src:
        nir = src.read(4).astype(np.float32)  # B8A (band 4 = index 3)
        red = src.read(3).astype(np.float32)  # B04
    denom = nir + red
    ndvi = np.where(denom != 0, (nir - red) / denom, 0.0)
    ndvi = np.where(np.isnan(ndvi), 0, ndvi)
    return ndvi


def load_label(path: Path) -> np.ndarray:
    """Load int8 label chip: 1=burn, 0=no-burn, -1=nodata."""
    with rasterio.open(path) as src:
        return src.read(1)


def find_matched_pairs(chips_dir: Path, labels_dir: Path) -> list:
    """Find chip files that have a matching label file."""
    chip_names = {f.name for f in chips_dir.glob("*.tif")}
    label_names = {f.name for f in labels_dir.glob("*.tif")}
    common = sorted(chip_names & label_names)
    return [(chips_dir / n, labels_dir / n) for n in common]


def plot_grid(
    pairs: list,
    n: int = 9,
    mode: str = "rgb",
    output: str = "outputs/verify_chips.png",
):
    """Plot n chip-label pairs in a grid."""
    n = min(n, len(pairs))
    cols = 3
    rows_per_sample = 1
    fig_rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(fig_rows, cols * 2, figsize=(cols * 6, fig_rows * 3))
    if fig_rows == 1:
        axes = axes[np.newaxis, :]

    for idx in range(n):
        chip_path, label_path = pairs[idx]
        row = idx // cols
        col = idx % cols

        ax_img = axes[row, col * 2]
        ax_lbl = axes[row, col * 2 + 1]

        if mode == "ndvi":
            data = load_chip_ndvi(chip_path)
            ax_img.imshow(data, cmap="RdYlGn", vmin=-0.2, vmax=0.8)
        else:
            data = load_chip_rgb(chip_path)
            ax_img.imshow(data)

        label = load_label(label_path)
        # Color map: -1=gray, 0=black, 1=red
        label_rgb = np.zeros((*label.shape, 3), dtype=np.float32)
        label_rgb[label == 1] = [1, 0, 0]      # burn = red
        label_rgb[label == 0] = [0.15, 0.15, 0.15]  # no-burn = dark
        label_rgb[label == -1] = [0.5, 0.5, 0.5]    # nodata = gray

        ax_lbl.imshow(label_rgb)

        short_name = chip_path.stem
        if len(short_name) > 35:
            short_name = short_name[:32] + "..."
        ax_img.set_title(f"{mode.upper()}\n{short_name}", fontsize=7)

        burn_px = int(np.sum(label == 1))
        nodata_px = int(np.sum(label == -1))
        ax_lbl.set_title(
            f"Label  burn={burn_px}  nodata={nodata_px}", fontsize=7,
        )

        ax_img.axis("off")
        ax_lbl.axis("off")

    # Hide unused axes
    for idx in range(n, fig_rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col * 2].axis("off")
        axes[row, col * 2 + 1].axis("off")

    plt.suptitle(
        f"Dataset Verification — {mode.upper()} vs Label  ({n} samples)",
        fontsize=12, y=1.0,
    )
    plt.tight_layout()

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def main():
    p = argparse.ArgumentParser(description="Verify chip-label alignment")
    p.add_argument("--chips_dir", default="data/chips")
    p.add_argument("--labels_dir", default="data/labels")
    p.add_argument("--mode", choices=["rgb", "ndvi"], default="rgb")
    p.add_argument("--n", type=int, default=9, help="Number of samples")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="outputs/verify_chips.png")
    args = p.parse_args()

    pairs = find_matched_pairs(Path(args.chips_dir), Path(args.labels_dir))
    if not pairs:
        print("ERROR: No matched chip-label pairs found.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(pairs)} matched pairs")
    rng = random.Random(args.seed)
    rng.shuffle(pairs)

    plot_grid(pairs, n=args.n, mode=args.mode, output=args.output)


if __name__ == "__main__":
    main()
