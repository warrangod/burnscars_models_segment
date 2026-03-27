#!/bin/bash
# Batch prediction script for PHETCHABUN yield_pred area
# Processes all dates in the input directory and saves predictions

set -e

# Configuration
INPUT_BASE="/fs6/sugarcane_burn_scars-sg/processing/Phetchabun"
OUTPUT_BASE="/fs6/sugarcane_burn_scars-sg/predicted/Phetchabun"
CHECKPOINT="/workspaces/fs1/tor_project/burnscars_models_segment/outputs/training/logs/version_12/checkpoints/burnscars-epoch=63-val_loss=0.0000.ckpt"

# Change to project directory
cd "/fs1/tor_project/burnscars_models_segment"

# Create output base directory
mkdir -p "${OUTPUT_BASE}"

# Get all date directories
DATE_DIRS=($(ls -d "${INPUT_BASE}"/20* 2>/dev/null | sort))

echo "========================================"
echo "Batch Prediction for PHETCHABUN"
echo "========================================"
echo "Input base: ${INPUT_BASE}"
echo "Output base: ${OUTPUT_BASE_HOST}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Total dates to process: ${#DATE_DIRS[@]}"
echo "========================================"
echo

# Process each date
for date_dir in "${DATE_DIRS[@]}"; do
    date=$(basename "${date_dir}")
    echo "========================================"
    echo "Processing date: ${date}"
    echo "========================================"

    # Check if required band files exist
    if ! ls "${date_dir}"/b2_*.tif 1> /dev/null 2>&1; then
        echo "❌ No b2 band file found, skipping..."
        echo
        continue
    fi

    # Run prediction via make (Makefile will convert paths for Docker)
    make predict-from-bands \
        BANDS_DIR="${date_dir}" \
        CKPT="${CHECKPOINT}" \
        OUTPUT="${OUTPUT_BASE}/${date}" \
        CHIP_SIZE=256 \
        OVERLAP=128 \
        THRESHOLD=0.5 \
        BATCH_SIZE=64

    echo "✅ Completed: ${date}"
    echo
done

echo "========================================"
echo "Batch Prediction Complete!"
echo "========================================"
echo "Total dates processed: ${#DATE_DIRS[@]}"
echo "Output location: ${OUTPUT_BASE_HOST}"
echo "========================================"
