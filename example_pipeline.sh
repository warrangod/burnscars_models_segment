#!/bin/bash
# Example Pipeline for Prithvi-EO-2.0-300M-BurnScars
# ตัวอย่างการใช้งานครบวงจร: จาก Sentinel-2 ไปจนถึง burn scar predictions

set -e  # Exit on error

echo "========================================"
echo "Prithvi Burn Scar Detection Pipeline"
echo "========================================"

# Configuration
SAFE_DIR="/fs7/sentinel2/tiles/47/P/QQ/S2C_MSIL2A_20250515T033551_N0511_R061_T47PQQ_20250515T091314.SAFE"
OUTPUT_BASE="data"
DATE="2025-05-15"

# Step 1: Data Preprocessing (Sentinel-2 -> 6 bands)
echo ""
echo "Step 1: Converting Sentinel-2 to 6-band format..."
python src/data_preprocessing.py \
  --input_safe "$SAFE_DIR" \
  --output_dir "$OUTPUT_BASE/processed" \
  --date "$DATE"

# Find the processed file
PROCESSED_FILE=$(find "$OUTPUT_BASE/processed" -name "*_6bands.tif" | head -1)
echo "Processed file: $PROCESSED_FILE"

# Step 2: Tiling (Large tile -> 256x256 chips)
echo ""
echo "Step 2: Tiling into 256x256 chips..."
python src/tiling.py \
  --input_tif "$PROCESSED_FILE" \
  --output_dir "$OUTPUT_BASE/chips" \
  --chip_size 256 \
  --overlap 128 \
  --min_valid_pixels 0.5

# Step 3: Inference (Pretrained Prithvi model)
echo ""
echo "Step 3: Running inference with Prithvi model..."
python src/inference.py \
  --input_chips "$OUTPUT_BASE/chips" \
  --output_dir "outputs/predictions" \
  --model "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars" \
  --batch_size 8 \
  --threshold 0.5 \
  --postprocess \
  --mosaic

echo ""
echo "========================================"
echo "Pipeline completed!"
echo "========================================"
echo "Results:"
echo "  - Predictions: outputs/predictions/"
echo "  - Mosaic: outputs/predictions/burn_scar_mosaic.tif"
echo "  - Stats: outputs/predictions/predictions_info.json"
echo "========================================"
