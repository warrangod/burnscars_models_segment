"""
train.py
========
Fine-tune Prithvi burn scar model using TerraTorch Python API.

Responsibilities:
1. Convert manifest CSVs to TerraTorch-compatible split .txt files.
2. Validate that all referenced chip and label files exist.
3. Build TerraTorch task + datamodule + Lightning Trainer and run training.

Usage (via Makefile / Docker):
    python -m src.train [--config CONFIG] [--splits-only] [--skip-validation]
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import albumentations as A
import lightning as L
import yaml
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    RichProgressBar,
)
from lightning.pytorch.loggers import TensorBoardLogger
from terratorch.datamodules import GenericNonGeoSegmentationDataModule
from terratorch.datasets import HLSBands
from terratorch.tasks import SemanticSegmentationTask

from src.utils import ensure_dir, setup_logging

log = logging.getLogger(__name__)

MANIFEST_DIR = Path("data/manifests")
SPLITS_DIR = Path("data/splits")
DEFAULT_CONFIG = Path("configs/terratorch_burnscars.yaml")
SPLIT_NAMES = ("train", "val", "test")

BAND_MAP = {
    "BLUE": HLSBands.BLUE,
    "GREEN": HLSBands.GREEN,
    "RED": HLSBands.RED,
    "NIR_NARROW": HLSBands.NIR_NARROW,
    "SWIR_1": HLSBands.SWIR_1,
    "SWIR_2": HLSBands.SWIR_2,
}


# ── Split conversion ───────────────────────────────────────────────────


def convert_manifests_to_splits(
    manifest_dir: Path = MANIFEST_DIR,
    splits_dir: Path = SPLITS_DIR,
) -> dict[str, int]:
    """Read manifest CSVs and write TerraTorch split .txt files.

    Each output line is the filename stem (no directory, no extension).
    """
    ensure_dir(splits_dir)
    counts: dict[str, int] = {}

    for split in SPLIT_NAMES:
        csv_path = manifest_dir / f"{split}.csv"
        txt_path = splits_dir / f"{split}.txt"

        if not csv_path.exists():
            log.warning("Manifest not found: %s — skipping", csv_path)
            continue

        stems: list[str] = []
        with open(csv_path, newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                stems.append(Path(row["image_chip"]).stem)

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for s in stems:
            if s not in seen:
                seen.add(s)
                unique.append(s)

        txt_path.write_text("\n".join(unique) + "\n")
        counts[split] = len(unique)
        log.info("Wrote %s: %d entries", txt_path, len(unique))

    return counts


# ── Data validation ────────────────────────────────────────────────────


def validate_data(manifest_dir: Path = MANIFEST_DIR) -> bool:
    """Verify that all chip/label files referenced in manifests exist."""
    ok = True

    for split in SPLIT_NAMES:
        csv_path = manifest_dir / f"{split}.csv"
        if not csv_path.exists():
            continue
        with open(csv_path, newline="") as fh:
            for row in csv.DictReader(fh):
                for col in ("image_chip", "label_chip"):
                    if not Path(row[col]).exists():
                        log.error("Missing [%s/%s]: %s", split, col, row[col])
                        ok = False

    # Cross-split duplicate check
    all_stems: dict[str, str] = {}
    for split in SPLIT_NAMES:
        csv_path = manifest_dir / f"{split}.csv"
        if not csv_path.exists():
            continue
        with open(csv_path, newline="") as fh:
            for row in csv.DictReader(fh):
                stem = Path(row["image_chip"]).stem
                if stem in all_stems and all_stems[stem] != split:
                    log.error(
                        "Duplicate across splits: %s in %s and %s",
                        stem, all_stems[stem], split,
                    )
                    ok = False
                all_stems[stem] = split

    if ok:
        log.info("Data validation passed")
    else:
        log.error("Data validation FAILED — fix issues before training")
    return ok


# ── Training ───────────────────────────────────────────────────────────


def build_datamodule(cfg: dict) -> GenericNonGeoSegmentationDataModule:
    """Build datamodule from config dict."""
    dc = cfg["data"]
    bands = [BAND_MAP[b] for b in cfg["model"]["backbone_bands"]]

    # Follow official TerraTorch pattern: list of transforms for train,
    # None for val/test (datamodule handles tensor conversion internally)
    train_transform = [A.D4(), A.pytorch.ToTensorV2()]

    return GenericNonGeoSegmentationDataModule(
        batch_size=dc["batch_size"],
        num_workers=dc["num_workers"],
        num_classes=dc["num_classes"],
        train_data_root=dc["train_data_root"],
        val_data_root=dc["val_data_root"],
        test_data_root=dc["test_data_root"],
        train_label_data_root=dc["train_label_data_root"],
        val_label_data_root=dc["val_label_data_root"],
        test_label_data_root=dc["test_label_data_root"],
        train_split=dc["train_split"],
        val_split=dc["val_split"],
        test_split=dc["test_split"],
        img_grep=dc["img_grep"],
        label_grep=dc["label_grep"],
        dataset_bands=bands,
        output_bands=bands,
        rgb_indices=[2, 1, 0],
        means=dc["means"],
        stds=dc["stds"],
        no_data_replace=dc.get("no_data_replace", 0.0),
        no_label_replace=dc.get("no_label_replace", -1),
        train_transform=train_transform,
        val_transform=None,
        test_transform=None,
    )


def build_task(cfg: dict) -> SemanticSegmentationTask:
    """Build SemanticSegmentationTask from config dict."""
    mc = cfg["model"]
    oc = cfg["optimizer"]
    sc = cfg.get("lr_scheduler", {})

    bands = [BAND_MAP[b] for b in mc["backbone_bands"]]
    model_args = dict(
        backbone=mc["backbone"],
        backbone_pretrained=mc["backbone_pretrained"],
        backbone_num_frames=mc.get("backbone_num_frames", 1),
        backbone_bands=bands,
        necks=mc["necks"],
        decoder=mc["decoder"],
        decoder_channels=mc["decoder_channels"],
        num_classes=mc["num_classes"],
    )

    # Optimizer hparams (only include weight_decay if specified)
    optimizer_hparams = {}
    if "weight_decay" in oc:
        optimizer_hparams["weight_decay"] = oc["weight_decay"]

    # Scheduler hparams (monitor is handled by TerraTorch task, not the scheduler)
    scheduler_hparams = {}
    if sc:
        scheduler_hparams["factor"] = sc.get("factor", 0.5)
        scheduler_hparams["patience"] = sc.get("patience", 4)

    return SemanticSegmentationTask(
        model_args=model_args,
        model_factory="EncoderDecoderFactory",
        loss=mc["loss"],
        ignore_index=mc["ignore_index"],
        lr=oc["lr"],
        optimizer=oc["name"],
        optimizer_hparams=optimizer_hparams if optimizer_hparams else None,
        scheduler=sc.get("name") if sc else None,
        scheduler_hparams=scheduler_hparams if scheduler_hparams else None,
        freeze_backbone=mc.get("freeze_backbone", False),
        freeze_decoder=mc.get("freeze_decoder", False),
        class_names=mc.get("class_names"),
    )


def build_trainer(cfg: dict) -> L.Trainer:
    """Build Lightning Trainer from config dict."""
    tc = cfg["trainer"]
    cc = tc["checkpoint"]
    ec = tc["early_stopping"]
    lc = tc["logger"]

    callbacks = [
        RichProgressBar(),
        LearningRateMonitor(logging_interval="epoch"),
        ModelCheckpoint(
            monitor=cc["monitor"],
            mode=cc["mode"],
            save_top_k=cc["save_top_k"],
            filename=cc["filename"],
        ),
        EarlyStopping(
            monitor=ec["monitor"],
            patience=ec["patience"],
            mode=ec["mode"],
        ),
    ]

    logger = TensorBoardLogger(
        save_dir=lc["save_dir"],
        name=lc["name"],
    )

    return L.Trainer(
        accelerator=tc.get("accelerator", "auto"),
        strategy=tc.get("strategy", "auto"),
        devices=tc.get("devices", "auto"),
        precision=tc.get("precision", "16-mixed"),
        max_epochs=tc.get("max_epochs", 30),
        default_root_dir=tc.get("default_root_dir", "outputs/training/"),
        callbacks=callbacks,
        logger=logger,
    )


def run_training(config_path: Path) -> int:
    """Load config, build components, and run training."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    L.seed_everything(cfg.get("seed", 42))

    log.info("Building datamodule...")
    datamodule = build_datamodule(cfg)

    log.info("Building model...")
    task = build_task(cfg)

    log.info("Building trainer...")
    trainer = build_trainer(cfg)

    log.info("Starting training...")
    trainer.fit(task, datamodule=datamodule)

    log.info("Training complete. Best checkpoint: %s",
             trainer.checkpoint_callback.best_model_path)
    return 0


# ── CLI ────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare splits and train burn scar model",
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help="Path to training YAML config (default: %(default)s)",
    )
    parser.add_argument(
        "--manifest-dir", type=Path, default=MANIFEST_DIR,
        help="Directory containing train/val/test CSV manifests",
    )
    parser.add_argument(
        "--splits-dir", type=Path, default=SPLITS_DIR,
        help="Output directory for split .txt files",
    )
    parser.add_argument(
        "--splits-only", action="store_true",
        help="Only generate split files, do not train",
    )
    parser.add_argument(
        "--skip-validation", action="store_true",
        help="Skip data validation checks",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    # Step 1: Convert manifests to split files
    log.info("Converting manifests to split files...")
    counts = convert_manifests_to_splits(args.manifest_dir, args.splits_dir)
    if not counts:
        log.error("No manifests found in %s", args.manifest_dir)
        return 1
    for split, n in counts.items():
        log.info("  %s: %d samples", split, n)

    # Step 2: Validate data
    if not args.skip_validation:
        log.info("Validating data...")
        if not validate_data(args.manifest_dir):
            return 1

    # Step 3: Train
    if args.splits_only:
        log.info("Splits generated. Skipping training (--splits-only).")
        return 0

    log.info("Starting training pipeline...")
    return run_training(args.config)


if __name__ == "__main__":
    sys.exit(main())
