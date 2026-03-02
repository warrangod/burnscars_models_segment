# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Guidelines

### Development Philosophy
- **Simplicity**: Write simple, straightforward code
- **Readability**: Make code easy to understand
- **Performance**: Consider performance without sacrificing readability
- **Maintainability**: Write code that's easy to update
- **Testability**: Ensure code is testable
- **Reusability**: Create reusable components and functions
- **Less Code = Less Debt**: Minimize code footprint

### Code Style

Follow PEP 8 for all Python code:

- **PEP 8 naming:** `snake_case` for functions/variables, `module_name`
- **Class names:** `PascalCase` (e.g., `BurnScarsProcessor`, `RasterDataHandler`)
- **Constants:** `UPPER_SNAKE_CASE` (e.g., `MAX_PARALLEL`, `NODATA_VALUE`, `DEFAULT_CRS`)
- **Document with docstrings:** All functions/classes require docstrings
- **Use f-strings:** For string formatting (e.g., `f"Processing {tile_id} for {date}"`)
- **4-space indentation:** Consistent throughout all code
- **Line length:** Maximum 88 characters (Black formatter standard)
- **Imports:** Organize in 3 sections (stdlib, third-party, local)
- **Comments:** Explain WHY, not WHAT
- **Logging:** Use logging module, not print statements

## Documentation Conventions

**IMPORTANT**: All generated Markdown files (except CLAUDE.md and README.md) MUST follow these naming, location, and formatting rules:

### File Location Convention
- **Root directory only**: `CLAUDE.md` and `README.md`
- **All other documentation**: Must be stored in `./docs` with proper categorization

### Documentation Directory Structure
```
docs/
├── guides/          # User guides, tutorials, how-to documents
│   └── *_YYYYMMDD.md
├── api/             # API documentation, integration guides
│   └── *_YYYYMMDD.md
├── architecture/    # Architecture decisions, design docs
│   └── *_YYYYMMDD.md
├── reports/         # Analysis reports, test results, benchmarks
│   └── *_YYYYMMDD.md
├── notes/           # Development notes, meeting notes, brainstorming
│   └── *_YYYYMMDD.md
└── examples/        # Example workflows, use cases
    └── *_YYYYMMDD.md
```

**Category Guidelines**:
- `guides/`: End-user documentation (quickstart, user manuals, troubleshooting)
- `api/`: Technical integration docs (API references, SDK usage)
- `architecture/`: Technical design (system architecture, data flow, decisions)
- `reports/`: Results and analysis (performance reports, test results, benchmarks)
- `notes/`: Internal documentation (dev notes, TODOs, ideas)
- `examples/`: Practical examples (workflow examples, case studies)

### File Naming Convention
- All `.md` files (except `CLAUDE.md` and `README.md`) must end with `*_YYYYMMDD.md` format
- Examples:
  - `docs/guides/QUICKSTART_20260123.md`
  - `docs/api/REST_API_20260115.md`
  - `docs/reports/PERFORMANCE_BENCHMARK_20260210.md`

### File Header Convention
Every generated `.md` file must start with an updated date and category header:
```markdown
# Document Title

**Updated**: YYYY-MM-DD
**Category**: [Guide|API|Architecture|Report|Note|Example]

[Rest of content...]
```

Example:
```markdown
# Burn Scar Detection Quick Start

**Updated**: 2026-01-23
**Category**: Guide

This guide explains how to...
```

### Language Requirement
**CRITICAL**: All documentation must be written in **English only**.

- All `.md` files, comments, and documentation strings should be in English
- Code comments should be in English
- Variable names, function names, and class names should use English
- Exception: `README.md` may contain Thai translations for local team members, but the primary content should be in English
- When generating new documentation, always use English regardless of the user's input language

**Why English**:
- International collaboration and model sharing
- Integration with global research community
- Prithvi model documentation is in English
- Technical terms are more precise in English

**When updating existing documentation**:
1. Create a new file with the current date suffix in the appropriate `./docs` subdirectory
2. Do NOT modify existing dated files (version control by date)
3. Update the main `README.md` to point to the latest version if needed
4. Ensure all new content is written in English

## Project Overview

This is a burn scar detection pipeline using IBM-NASA's Prithvi-EO-2.0-300M-BurnScars foundation model. The pipeline processes Sentinel-2 satellite imagery to detect burned areas using deep learning semantic segmentation.

**Model**: [ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars)
**Framework**: TerraTorch, PyTorch Lightning
**Data**: Sentinel-2 L2A imagery from `/fs7/sentinel2/tiles` (pre-2025) and `/fs2/sentinel2/tiles` (2025+)

## Core Commands

### Setup and Testing
```bash
# Install dependencies
pip install -r requirements.txt

# Verify installation and environment
python test_setup.py
```

### Full Pipeline
```bash
# Run complete pipeline (preprocessing → tiling → inference)
./example_pipeline.sh
```

### Individual Pipeline Steps

**1. Data Preprocessing** (Sentinel-2 SAFE → 6-band GeoTIFF)
```bash
# Single SAFE directory
python src/data_preprocessing.py \
  --input_safe /fs7/sentinel2/tiles/47/P/QQ/S2C_MSIL2A_YYYYMMDD*.SAFE \
  --output_dir data/processed \
  --date YYYY-MM-DD

# Batch processing with pattern
python src/data_preprocessing.py \
  --input_pattern "/fs7/sentinel2/tiles/47/P/QQ/*.SAFE" \
  --output_dir data/processed
```

**2. Tiling** (Large tiles → 512x512 chips)
```bash
# Single file
python src/tiling.py \
  --input_tif data/processed/T47PQQ_20250515_6bands.tif \
  --output_dir data/chips \
  --chip_size 512 \
  --overlap 0

# Batch processing
python src/tiling.py \
  --input_pattern "data/processed/*_6bands.tif" \
  --output_dir data/chips
```

**3. Inference** (Pretrained model)
```bash
python src/inference.py \
  --input_chips data/chips \
  --output_dir outputs/predictions \
  --model ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars \
  --batch_size 8 \
  --threshold 0.5 \
  --postprocess \
  --mosaic
```

**4. Training** (Finetuning with labeled data)
```bash
python src/train.py \
  --data_dir data/chips \
  --labels_dir data/labels \
  --output_dir outputs/models \
  --epochs 50 \
  --batch_size 4 \
  --lr 0.0001 \
  --augment
```

**5. Visualization**
```bash
# Single chip
python src/visualize.py --mode single \
  --image data/chips/xxx.tif \
  --prediction outputs/predictions/xxx_pred.tif \
  --probability outputs/predictions/xxx_prob.tif

# Batch visualization
python src/visualize.py --mode batch \
  --chips_dir data/chips \
  --predictions_dir outputs/predictions \
  --max_samples 10

# Summary report
python src/visualize.py --mode report \
  --predictions_info outputs/predictions/predictions_info.json
```

## Architecture

### Pipeline Flow

```
Sentinel-2 SAFE        → data_preprocessing.py → 6-band GeoTIFF (10m resolution)
  (.SAFE directory)                              (B02,B03,B04,B08,B11,B12)
                                                           ↓
                        → tiling.py            → 512x512 chips + metadata JSON
                                                           ↓
                        → inference.py         → Binary masks + probability maps
                          (Prithvi model)                  ↓
                        → visualize.py         → RGB overlays + reports
```

### Critical Data Format Requirements

**Prithvi Model Input Specification**:
- **Bands**: Exactly 6 bands in this order:
  1. Blue (B02) - 10m
  2. Green (B03) - 10m
  3. Red (B04) - 10m
  4. Narrow NIR (B08) - 10m
  5. SWIR (B11) - 20m → **must resample to 10m**
  6. SWIR 2 (B12) - 20m → **must resample to 10m**

- **Chip Size**: 512x512 pixels (fixed)
- **Normalization**: HLS standard (mean/std in `config.yaml`)
- **Format**: GeoTIFF float32 with CRS metadata

**Output Format**:
- Binary masks: uint8 (0=no burn, 1=burn, 255=no-data)
- Probability maps: float32 (0.0-1.0)

### Key Classes and Modules

**src/data_preprocessing.py**:
- `Sentinel2ToPrithviConverter`: Handles SAFE directory navigation, band extraction, 20m→10m resampling, and baseline correction
- `apply_baseline_correction()`: Applies offset correction for data after 2022-01-25 (-1000 offset, then /10000 to reflectance)
- `find_band_file()`: Navigates SAFE structure (`GRANULE/L2A_*/IMG_DATA/R{10,20}m/*.jp2`)

**src/tiling.py**:
- `ImageTiler`: Handles spatial tiling with overlap support and validity checking
- `is_valid_chip()`: Filters chips by minimum valid pixel ratio (default 50%)
- Saves chip metadata JSON with bounds, transforms, CRS for reconstruction

**src/inference.py**:
- `PrithviInference`: Wraps TerraTorch model loading and inference
- `ChipDataset`: Handles HLS normalization and NaN handling
- `predict_batch()`: Batch inference with post-processing (morphological opening, min area filtering)
- `mosaic_predictions()`: Uses GDAL VRT for efficient merging

**src/train.py**:
- `BurnScarSegmentationModel`: PyTorch Lightning module with IoU metrics
- `BurnScarDataset`: Training dataset with Albumentations augmentation
- `find_matching_pairs()`: Matches image chips to label masks by filename

**src/visualize.py**:
- `visualize_chip_prediction()`: Creates multi-panel comparison plots
- `visualize_overlay()`: RGB overlay with burn scar transparency
- `create_summary_report()`: Aggregates statistics from predictions_info.json

### Integration with Existing Codebase

This project can be integrated with `/fs1/tor_project/burnscars_models_sugarcane/src/burn_scars_s2_processing.py`:

1. Use `burn_scars_s2_processing.py` for Sentinel-2 data querying (API + local fallback)
2. Use this pipeline for Prithvi-based burn scar detection
3. Both use shared utilities from `gdal_utils.py` and `thcom_common.api_query`

The preprocessing module imports from the parent project:
```python
parent_dir = Path(__file__).resolve().parent.parent.parent / 'burnscars_models_sugarcane' / 'src'
from gdal_utils import read_raster_as_xarray
```

## Configuration

All settings are in `config.yaml`:
- **Model**: HuggingFace model name, class weights
- **Data**: Band order, normalization params, chip size, Sentinel-2 paths
- **Training**: Epochs, batch size, learning rate, augmentation settings
- **Inference**: Threshold, post-processing parameters, device (cuda/cpu)
- **Hardware**: GPU IDs, num workers

Modify `config.yaml` for custom settings rather than passing many CLI arguments.

## Data Paths

- **Sentinel-2 Source**:
  - `/fs7/sentinel2/tiles/{zone}/{letter1}/{letter2}/*.SAFE` (pre-2025)
  - `/fs2/sentinel2/tiles/{zone}/{letter1}/{letter2}/*.SAFE` (2025+)
- **Processed**: `data/processed/*_6bands.tif`
- **Chips**: `data/chips/*_r{row:03d}_c{col:03d}.tif`
- **Labels**: `data/labels/*_r{row:03d}_c{col:03d}.tif` (for training)
- **Predictions**: `outputs/predictions/*_{pred,prob}.tif`
- **Models**: `outputs/models/checkpoints/*.ckpt`

## Common Issues

**"No module named 'terratorch'"**: `pip install terratorch`

**CUDA out of memory**: Reduce `--batch_size` or use `--device cpu`

**"No chip files found"**: Verify preprocessing and tiling completed successfully with `ls -lh data/processed/` and `ls -lh data/chips/`

**Wrong band order**: Prithvi requires bands in exact order (B02,B03,B04,B08,B11,B12). The preprocessing script handles this automatically.

**Missing geospatial metadata**: All intermediate files must preserve CRS and transform attributes. Use rasterio profile copying, not raw numpy arrays.

## Performance Notes

- **Preprocessing**: ~1-2 min/tile
- **Tiling**: ~30 sec/tile
- **Inference**: ~0.5-1 sec/chip (GPU), ~5-10 sec/chip (CPU)
- **Full pipeline**: ~5-10 min/tile (GPU)

Use GPU for inference (10-20x faster than CPU). Batch processing is supported for all steps.

## Model Details

**Prithvi-EO-2.0-300M** is a temporal foundation model pretrained on HLS data. The burn scars variant uses UNetDecoder (not UperNet) and was finetuned on ~800 labeled 512x512 chips from continental US.

**Metrics** (from paper):
- Test IoU (Burned): 87.52%
- Test mIoU: 93.00%

The model outputs logits for binary classification. Apply softmax and threshold (default 0.5) to get burn predictions.

## Label Format for Training

Labels must be:
- Same size as image chips (512x512)
- Single-band uint8 or int64
- Values: 0=no burn, 1=burn, -1=ignore (clouds/no-data)
- Filename matching: `data/labels/{chip_name}.tif` for `data/chips/{chip_name}.tif`

The training script searches for labels with suffixes: `_mask.tif`, `_label.tif`, or same name.
