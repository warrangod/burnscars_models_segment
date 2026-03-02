#!/bin/bash
set -e

export PATH="/opt/venv/bin:$PATH"
export PYTHONPATH="/opt/venv/lib/python3.10/site-packages"

# Path roots (enable fix_data_path() pattern)
export SEGMENT_HOME="/workspaces"
export SEGMENT_CONFIG="/workspaces/config.yaml"

# HuggingFace model cache
export HF_HOME="/workspaces/.cache/huggingface"
export TRANSFORMERS_CACHE="/workspaces/.cache/huggingface"

# GPU visibility
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Sentinel-2 data roots inside container
export S2_ROOT_2025="/workspaces/fs2/sentinel2/tiles"
export S2_ROOT_PRE2025="/workspaces/fs7/sentinel2/tiles"

cd /workspaces

echo "🔥 Burn Scar Segmentation Environment Ready"
echo "📍 Project Directory: $(pwd)"
echo "🐍 Python: $(/opt/venv/bin/python --version 2>&1)"
echo "📦 Virtual Environment: /opt/venv"

# Quick GPU check (non-blocking)
/opt/venv/bin/python -c "import torch; print('🖥️  CUDA available:', torch.cuda.is_available()); \
    print('🎮 GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')" \
    2>/dev/null || echo "⚠️  GPU check skipped (torch not available)"

echo ""

exec "$@"
