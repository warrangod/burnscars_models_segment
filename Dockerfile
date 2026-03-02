# Burn Scar Segmentation Docker Environment
# Base: GIP CPU base image (v1.0.2) + GPU support via NVIDIA Container Runtime
# PyTorch CUDA wheels installed explicitly; CUDA libs injected by nvidia-container-runtime at runtime

FROM ghcr.io/abcdotaom-thaicom/gip-dev-cpu-base:v1.0.2

ARG DEBIAN_FRONTEND=noninteractive

# Build-time user config (matches legacy pattern)
ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=1000

# Environment paths (match legacy pattern exactly)
ENV PATH="/opt/venv/bin:/usr/local/bin:/usr/bin:/bin"
ENV PYTHONPATH="/opt/venv/lib/python3.10/site-packages"

# GPU-specific environment (used by nvidia-container-runtime to expose GPU into container)
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV CUDA_HOME=/usr/local/cuda

# HuggingFace model cache (persistent across sessions via volume mount)
ENV HF_HOME=/workspaces/.cache/huggingface
ENV TRANSFORMERS_CACHE=/workspaces/.cache/huggingface

# System dependencies
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# Step 1: Install PyTorch with CUDA 12.1 wheels FIRST (must match host CUDA driver ≥530)
# Using explicit index-url to guarantee GPU build — not CPU-only wheel
RUN uv pip install --python=/opt/venv/bin/python --no-cache-dir \
    torch>=2.0.0 torchvision \
    --index-url https://download.pytorch.org/whl/cu121

# Step 2: Install remaining Python dependencies
COPY requirements.txt /tmp/requirements.txt
RUN uv pip install --python=/opt/venv/bin/python --no-cache-dir -r /tmp/requirements.txt

# Optional: private thcom_common library
# Use --mount=type=secret to avoid exposing PAT in image layers
# RUN --mount=type=secret,id=github_pat \
#     uv pip install --python=/opt/venv/bin/python \
#     git+https://$(cat /run/secrets/github_pat)@github.com/thaicomplc/thcom_common.git@0.0.1

# Verify critical dependencies are installed correctly
# Note: torch.cuda.is_available() is False at BUILD time (no GPU in builder)
#       but will be True at runtime when nvidia-container-runtime injects CUDA libs
RUN /opt/venv/bin/python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build (runtime check):', torch.version.cuda)" && \
    /opt/venv/bin/python -c "from terratorch.tasks import SemanticSegmentationTask; print('TerraTorch OK')" && \
    /opt/venv/bin/python -c "import rasterio; print('rasterio OK:', rasterio.__version__)" && \
    /opt/venv/bin/python -c "from osgeo import gdal; print('GDAL OK:', gdal.VersionInfo())" && \
    /opt/venv/bin/python -c "import cv2; print('OpenCV OK:', cv2.__version__)" && \
    /opt/venv/bin/python -c "import albumentations; print('Albumentations OK:', albumentations.__version__)"

COPY docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

WORKDIR /workspaces

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["bash"]
