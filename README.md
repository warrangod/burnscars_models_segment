# Prithvi-EO-2.0-300M-BurnScars - Burn Scar Detection

This project uses IBM-NASA Geospatial Prithvi-EO-2.0-300M-BurnScars model for burn scar detection from Sentinel-2 imagery.

## Unified Pipeline Architecture

**NEW**: This project now uses a unified pipeline for consistent training and prediction:

1. **Feature Generation** ([burnscars_models_sugarcane](/fs1/tor_project/burnscars_models_sugarcane/)): Generate 6-band Sentinel-2 features
2. **Dataset Preparation** ([dataset_preparation.py](src/dataset_preparation.py)): Create training chips with labels
3. **Training** ([train.py](src/train.py)): Fine-tune Prithvi model
4. **Prediction** ([predict_from_bands.py](src/predict_from_bands.py)): Run inference with trained models

**Key Benefits**:
- Single source of truth for 6-band features
- Consistent preprocessing between training and inference
- Reduced data drift and improved reproducibility

## Project Structure

```
burnscars_models_segment/
├── README.md                    # This document
├── requirements.txt             # Python dependencies
├── config.yaml                  # Configuration file
├── Makefile                     # Docker commands
├── src/
│   ├── data_preprocessing.py   # Sentinel-2 to Prithvi 6-band format (legacy)
│   ├── dataset_preparation.py  # NEW: Unified dataset preparation pipeline
│   ├── predict_from_bands.py   # NEW: Prediction from separate band files
│   ├── tiling.py               # Tile large images into chips
│   ├── inference.py            # Legacy inference script
│   ├── train.py                # Training script for finetuning
│   └── utils.py                # Utility functions
├── data/
│   ├── raw/                    # Labeled change-detection scenes
│   ├── processed/              # Processed 6-band data + cloud masks
│   ├── chips/                  # Image chips for training
│   ├── labels/                 # Burn scar masks (for training)
│   └── manifests/              # Train/val/test split CSV files
├── outputs/
│   ├── predictions/            # Inference results
│   ├── training/               # Training logs and checkpoints
│   └── models/                 # Trained models
└── docs/                       # Documentation
    ├── guides/                 # User guides
    ├── api/                    # API documentation
    ├── architecture/           # Technical design docs
    ├── reports/                # Analysis reports
    ├── notes/                  # Development notes
    └── examples/               # Example workflows
```

## Prithvi Model Requirements

### Input Requirements
- **Image Format**: HLS-like format (Harmonized Landsat Sentinel)
- **Chip Size**: 256x256 pixels (default) or 512x512
- **Bands**: 6 bands in this exact order:
  1. Blue (B02) - 10m
  2. Green (B03) - 10m
  3. Red (B04) - 10m
  4. **Narrow NIR (B8A) - 10m** ← **CRITICAL: Use B8A, NOT B08!**
  5. SWIR (B11) - 20m → must resample to 10m
  6. SWIR 2 (B12) - 20m → must resample to 10m

**Important**: B8A (865nm) is the narrow NIR band required by Prithvi. Using B08 (842nm) will degrade predictions.

### Output
- **Binary Segmentation Mask**:
  - Class 0: No burned areas
  - Class 1: Burned areas
  - Class -1: No data/clouds (optional)

## Installation

```bash
cd /fs1/tor_project/burnscars_models_segment
pip install -r requirements.txt
```

## Usage

### Unified Pipeline (Recommended)

#### Step 1: Generate Feature Bands

Using the sugarcane project's Makefile:

```bash
cd /fs1/tor_project/burnscars_models_sugarcane

# Process a province
make process-province PROVINCE=KHON_KAEN DATE=2025-01-25

# Output: /fs6/sugarcane_burn_scars/processing/KHON_KAEN/2025-01-25/
#   ├── b2_KHON_KAEN_2025-01-25.tif
#   ├── b3_KHON_KAEN_2025-01-25.tif
#   ├── b4_KHON_KAEN_2025-01-25.tif
#   ├── b8a_KHON_KAEN_2025-01-25.tif  ← Note: b8a not b8
#   ├── b11_KHON_KAEN_2025-01-25.tif
#   └── b12_KHON_KAEN_2025-01-25.tif
```

#### Step 2: Prepare Training Dataset

```bash
cd /fs1/tor_project/burnscars_models_segment

# Via Docker
docker compose run --rm burnscars-dev python src/dataset_preparation.py \
    --input_dir data/raw/change-detection \
    --output_dir data \
    --chip_size 256

# Output: data/chips/, data/labels/, data/manifests/
```

#### Step 3: Train Model

```bash
# Via Docker with GPU
docker compose run --rm --gpus all burnscars-dev python src/train.py \
    --data_dir data \
    --output_dir outputs/training \
    --epochs 50
```

#### Step 4: Run Predictions

```bash
# From pre-separated band files
docker compose run --rm --gpus all burnscars-dev python src/predict_from_bands.py \
    --bands-dir /fs6/sugarcane_burn_scars/processing/KHON_KAEN/2025-01-25 \
    --checkpoint outputs/training/logs/version_X/checkpoints/burnscars-epoch=XX.ckpt \
    --output outputs/predictions/KHON_KAEN_2025-01-25
```

### Legacy Pipeline

For backward compatibility, the legacy scripts are still available:

#### 1. Data Preprocessing (Convert Sentinel-2 to 6 bands)

```bash
python src/data_preprocessing.py \
  --input_safe /fs7/sentinel2/tiles/47/P/QQ/S2C_MSIL2A_20250515T033551.N0511.R061.T47PQQ.SAFE \
  --output_dir data/processed
```

#### 2. Tiling (Split into chips)

```bash
python src/tiling.py \
  --input_tif data/processed/T47PQQ_20250515_6bands.tif \
  --output_dir data/chips \
  --chip_size 256
```

#### 3. Inference (Legacy)

```bash
python src/inference.py \
  --input_chips data/chips \
  --output_dir outputs/predictions \
  --model ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars
```

#### 4. Training (Legacy)

```bash
python src/train.py \
  --data_dir data/chips \
  --labels_dir data/labels \
  --output_dir outputs/models \
  --epochs 50
```

## Integration with Existing Code

This project integrates with `/fs1/tor_project/burnscars_models_sugarcane/`:

**Unified Pipeline** (Recommended):
1. Use `burnscars_models_sugarcane/Makefile` to generate 6-band features
2. Use `dataset_preparation.py` to create training chips
3. Use `predict_from_bands.py` for inference with trained models

**Key Files**:
- **Feature Generation**: `/fs1/tor_project/burnscars_models_sugarcane/src/burn_scars_s2_processing.py`
- **Dataset Prep**: `src/dataset_preparation.py`
- **Prediction**: `src/predict_from_bands.py`
- **Training**: `src/train.py`

## Visualization

View predictions with visualizations:

```bash
# Single chip visualization
python src/visualize.py \
  --mode single \
  --image data/chips/T47PQQ_20250515_6bands_r000_c000.tif \
  --prediction outputs/predictions/T47PQQ_20250515_6bands_r000_c000_pred.tif \
  --probability outputs/predictions/T47PQQ_20250515_6bands_r000_c000_prob.tif \
  --output outputs/viz_sample.png

# Batch visualization (top 10 chips)
python src/visualize.py \
  --mode batch \
  --chips_dir data/chips \
  --predictions_dir outputs/predictions \
  --output outputs/visualizations \
  --max_samples 10

# Overlay visualization
python src/visualize.py \
  --mode overlay \
  --image data/chips/T47PQQ_20250515_6bands_r000_c000.tif \
  --prediction outputs/predictions/T47PQQ_20250515_6bands_r000_c000_pred.tif \
  --output outputs/overlay.png

# Summary report
python src/visualize.py \
  --mode report \
  --predictions_info outputs/predictions/predictions_info.json \
  --output outputs/summary_report.txt
```

## Testing

Verify installation is complete:

```bash
python test_setup.py
```

## Performance

- **Preprocessing**: ~1-2 min/tile
- **Tiling**: ~30 sec/tile (depends on size)
- **Inference**: ~0.5-1 sec/chip (GPU), ~5-10 sec/chip (CPU)
- **Full pipeline**: ~5-10 min/tile (GPU)

## Documentation

For detailed guides and documentation, see the [docs/](docs/) directory:

### New Unified Pipeline
- [Unified Pipeline Quick Start](docs/guides/QUICKSTART_UNIFIED_20260310.md) - Get started with the unified pipeline
- [Dataset Preparation Guide](docs/guides/DATASET_PREPARATION_20260310.md) - Complete dataset preparation workflow
- [Pipeline Architecture](docs/architecture/PIPELINE_REFACTOR_20260310.md) - Technical architecture and design decisions

### Legacy Documentation
- [Original Quick Start](docs/guides/QUICKSTART_20260123.md) - Original getting started guide
- [Documentation Index](docs/README.md) - All available documentation

## Troubleshooting

See [Quick Start Guide](docs/guides/QUICKSTART_20260123.md#troubleshooting) for common issues.

## Reference

- **Model**: [ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars)
- **Paper**: [Prithvi-EO-2.0: A Versatile Multi-Temporal Foundation Model for Earth Observation Applications](https://arxiv.org/abs/2412.02732)
- **Library**: [TerraTorch](https://github.com/IBM/terratorch)
