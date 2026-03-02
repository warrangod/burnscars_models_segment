# Prithvi-EO-2.0-300M-BurnScars - Burn Scar Detection

This project uses IBM-NASA Geospatial Prithvi-EO-2.0-300M-BurnScars model for burn scar detection from Sentinel-2 imagery.

## Project Structure

```
burnscars_models_segment/
├── README.md                    # This document
├── requirements.txt             # Python dependencies
├── config.yaml                  # Configuration file
├── src/
│   ├── data_preprocessing.py   # Convert Sentinel-2 to Prithvi format (6 bands)
│   ├── tiling.py               # Tile large images into 512x512 chips
│   ├── inference.py            # Run inference with pretrained model
│   └── train.py                # Training script for finetuning
├── data/
│   ├── raw/                    # Sentinel-2 raw data
│   ├── processed/              # Processed 6-band data
│   ├── chips/                  # 512x512 chips
│   └── labels/                 # Burn scar masks (for training)
├── outputs/
│   ├── predictions/            # Inference results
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
- **Chip Size**: 512x512 pixels
- **Bands**: 6 bands in this exact order:
  1. Blue (B02) - 10m
  2. Green (B03) - 10m
  3. Red (B04) - 10m
  4. Narrow NIR (B08) - 10m
  5. SWIR (B11) - 20m → must resample to 10m
  6. SWIR 2 (B12) - 20m → must resample to 10m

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

### 1. Data Preprocessing (Convert Sentinel-2 to 6 bands)

```bash
python src/data_preprocessing.py \
  --input_safe /fs7/sentinel2/tiles/47/P/QQ/S2C_MSIL2A_20250515T033551_N0511_R061_T47PQQ_20250515T091314.SAFE \
  --output_dir data/processed
```

### 2. Tiling (Split into 512x512 chips)

```bash
python src/tiling.py \
  --input_tif data/processed/T47PQQ_20250515_6bands.tif \
  --output_dir data/chips \
  --chip_size 512 \
  --overlap 0
```

### 3. Inference (Run pretrained model)

```bash
python src/inference.py \
  --input_chips data/chips \
  --output_dir outputs/predictions \
  --model ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars
```

### 4. Training (When labeled data is available)

```bash
python src/train.py \
  --data_dir data/chips \
  --labels_dir data/labels \
  --output_dir outputs/models \
  --epochs 50 \
  --batch_size 4
```

## Integration with Existing Code

Can be integrated with `/fs1/tor_project/burnscars_models_sugarcane/src/burn_scars_s2_processing.py`:

1. Use `burn_scars_s2_processing.py` to query and retrieve Sentinel-2 data
2. Use `data_preprocessing.py` to convert to 6-band format
3. Use `tiling.py` and `inference.py` to run Prithvi model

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

- [Quick Start Guide](docs/guides/QUICKSTART_20260123.md) - Get started quickly
- [Documentation Index](docs/README.md) - All available documentation

## Troubleshooting

See [Quick Start Guide](docs/guides/QUICKSTART_20260123.md#troubleshooting) for common issues.

## Reference

- **Model**: [ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars)
- **Paper**: [Prithvi-EO-2.0: A Versatile Multi-Temporal Foundation Model for Earth Observation Applications](https://arxiv.org/abs/2412.02732)
- **Library**: [TerraTorch](https://github.com/IBM/terratorch)
