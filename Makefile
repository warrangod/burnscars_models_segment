SHELL := /bin/bash
UID := $(shell id -u)
GID := $(shell id -g)
USER := $(shell id -un)

export UID GID USER

IMAGE_NAME ?= burnscars-segment-dev
IMAGE_TAG ?= latest
FULL_IMAGE := $(IMAGE_NAME):$(IMAGE_TAG)
SERVICE := burnscars-segment-dev

# ========== ENVIRONMENT ==========

# Generate .env file from current user context
gen-env:
	@echo "UID=$(shell id -u)" > .env
	@echo "GID=$(shell id -g)" >> .env
	@echo "USER=$(shell id -un)" >> .env
	@echo "CUDA_VISIBLE_DEVICES=$${CUDA_VISIBLE_DEVICES:-0}" >> .env
	@echo "HF_HOME=/workspaces/.cache/huggingface" >> .env
	@echo "✅ .env generated with UID=$(UID), GID=$(GID), USER=$(USER)"

# First-time setup: gen-env → rebuild → up → shell
start:
	@$(MAKE) gen-env
	@$(MAKE) rebuild
	@$(MAKE) up
	@echo "🖥️  Entering shell..."
	@$(MAKE) shell

# Start container and open shell (up → bash)
dev:
	@$(MAKE) up
	@echo "🔁 Container started. Entering container shell..."
	@$(MAKE) shell

# Rebuild and restart (rebuild → up → bash)
restart:
	@$(MAKE) rebuild
	@$(MAKE) up
	@echo "🔁 Container restarted. Entering container shell..."
	@$(MAKE) shell

# Open shell in running container
shell:
	docker compose exec $(SERVICE) bash

# Check container status
status:
	docker compose ps -a

# View container logs
logs:
	docker compose logs -f --tail=100 $(SERVICE)

# Verify all dependencies (PyTorch, CUDA, TerraTorch, geospatial)
test-env:
	@echo "🧪 Testing Burn Scar Segmentation Environment..."
	docker compose run --rm $(SERVICE) python -c "import torch; print('✅ PyTorch:', torch.__version__); print('✅ CUDA available:', torch.cuda.is_available())"
	docker compose run --rm $(SERVICE) python -c "from terratorch.tasks import SemanticSegmentationTask; print('✅ TerraTorch OK')"
	docker compose run --rm $(SERVICE) python -c "import rasterio; print('✅ rasterio:', rasterio.__version__)"
	docker compose run --rm $(SERVICE) python -c "from osgeo import gdal; print('✅ GDAL:', gdal.VersionInfo())"
	docker compose run --rm $(SERVICE) python -c "import cv2; print('✅ OpenCV:', cv2.__version__)"
	docker compose run --rm $(SERVICE) python -c "import albumentations; print('✅ Albumentations:', albumentations.__version__)"
	docker compose run --rm $(SERVICE) python -c "import geopandas; print('✅ geopandas:', geopandas.__version__)"

# Extended health check (test-env + HF cache + fs mounts + VRAM)
doctor:
	@echo "🩺 Checking environment..."
	@docker info >/dev/null 2>&1 && echo "✅ Docker daemon is running" || echo "❌ Docker not running"
	@docker compose version >/dev/null 2>&1 && echo "✅ Docker Compose is installed" || echo "❌ Missing Docker Compose"
	@nvidia-smi >/dev/null 2>&1 && echo "✅ NVIDIA driver accessible" || echo "⚠️  nvidia-smi not found"
	@echo "👤 User: $(USER) (UID: $(UID), GID: $(GID))"
	@echo "📁 Current directory: $(PWD)"
	@ls -la /fs1 >/dev/null 2>&1 && echo "✅ /fs1 accessible" || echo "⚠️  /fs1 not accessible"
	@ls -la /fs2 >/dev/null 2>&1 && echo "✅ /fs2 accessible (Sentinel-2 2025+)" || echo "⚠️  /fs2 not accessible"
	@ls -la /fs7 >/dev/null 2>&1 && echo "✅ /fs7 accessible (Sentinel-2 pre-2025)" || echo "⚠️  /fs7 not accessible"
	@[ -f .env ] && echo "✅ .env exists" || echo "⚠️  .env missing — run: make gen-env"
	@[ -d .cache/huggingface ] && echo "✅ HF cache exists" || echo "ℹ️  HF cache not yet populated (will auto-download on first run)"

# ========== DOCKER ==========

# Build image (with cache)
build:
	docker compose build

# Build image (no cache)
rebuild:
	docker compose build --no-cache --force-rm

# Start container in background
up: gen-env
	@echo "👤 User: $(USER) (UID=$(UID), GID=$(GID))"
	docker compose up -d

# Stop container
down:
	docker compose down

# Stop and remove volumes
clean:
	docker compose down --volumes --remove-orphans

# Full cleanup (image + builder cache)
deepclean:
	docker compose down --volumes --remove-orphans
	docker image prune -f
	docker builder prune -af

# View Docker disk usage
disk-usage:
	docker system df

# ========== PIPELINE ==========

# Preprocess: Sentinel-2 SAFE → 6-band GeoTIFF
# Usage: make preprocess SAFE=<path_to_safe_dir>
preprocess:
	@if [ -z "$(SAFE)" ]; then \
		echo "❌ Please provide SAFE parameter"; \
		echo "Usage: make preprocess SAFE=/fs7/sentinel2/tiles/47/P/QQ/S2C_MSIL2A_20240115.SAFE"; \
		exit 1; \
	fi
	@echo "🛰️  Preprocessing Sentinel-2 SAFE: $(SAFE)"
	docker compose run --rm $(SERVICE) python src/data_preprocessing.py \
		--input_safe "$(SAFE)" \
		--output_dir data/processed $(ARGS)

# Tile: large GeoTIFFs → 512x512 chips
tile:
	@echo "✂️  Tiling processed images to 512x512 chips..."
	docker compose run --rm $(SERVICE) python src/tiling.py \
		--input_pattern "data/processed/*_6bands.tif" \
		--output_dir data/chips $(ARGS)

# Train: fine-tune Prithvi model
# Usage: make train ARGS='--epochs 50 --batch_size 4'
train:
	@echo "🏋️  Training Prithvi model..."
	docker compose run --rm $(SERVICE) python src/train.py \
		--data_dir data/chips \
		--labels_dir data/labels \
		--output_dir outputs/models $(ARGS)

# Infer: run inference on chips
# Usage: make infer CHIPS=data/chips ARGS="--batch_size 8 --device cuda"
infer:
	@if [ -z "$(CHIPS)" ]; then \
		echo "❌ Please provide CHIPS parameter"; \
		echo "Usage: make infer CHIPS=data/chips ARGS='--batch_size 8'"; \
		exit 1; \
	fi
	@echo "🔍 Running inference on chips: $(CHIPS)"
	docker compose run --rm $(SERVICE) python src/inference.py \
		--input_chips "$(CHIPS)" \
		--output_dir outputs/predictions \
		--model ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars $(ARGS)

# Visualize: generate prediction visualizations
visualize:
	@echo "📊 Generating prediction visualizations..."
	docker compose run --rm $(SERVICE) python src/visualize.py \
		--mode batch \
		--chips_dir data/chips \
		--predictions_dir outputs/predictions $(ARGS)

# Dataset: prepare training dataset (discover scenes → extract bands → chip)
# Usage: make dataset
#        make dataset ARGS='--overwrite --verbose'
#        make dataset ARGS='--chip_size 512 --min_burn_pixels 5'
dataset:
	@echo "📦 Preparing training dataset (Sentinel-2 → chips)..."
	docker compose run --rm $(SERVICE) python src/dataset_preparation.py \
		--input_dir  data/raw/change-detection \
		--output_dir data \
		--chip_size  512 \
		--min_valid_pixels 0.5 \
		--min_burn_pixels  10 \
		--train_ratio 0.70 \
		--val_ratio   0.15 \
		--seed 42 \
		$(ARGS)

# Dataset dry-run: discover and print scenes only (no extraction)
dataset-dry-run:
	@echo "🔍 Dry-run: discovering scenes only..."
	docker compose run --rm $(SERVICE) python -c "
import sys; sys.path.insert(0, 'src')
from dataset_preparation import discover_scenes
from data_preprocessing import find_safe_directory
from pathlib import Path
scenes = discover_scenes(Path('data/raw/change-detection'))
print(f'Total scenes: {len(scenes)}')
for s in scenes:
    safe = find_safe_directory(s.tile_id, s.post_date) if s.tile_id and s.post_date else None
    status = '✅' if safe else ('⚠️ Pattern C' if not s.tile_id else '❌ no SAFE')
    print(f'  {status} [{s.category:8s}] {s.scene_id[:50]:50s}  tile={s.tile_id or "NONE":8s}  date={s.post_date}')
"

# Full pipeline: preprocess → tile → infer
pipeline:
	@echo "🔄 Running full pipeline via example_pipeline.sh..."
	docker compose run --rm $(SERVICE) bash example_pipeline.sh

# ========== HELP ==========

help:
	@echo "🔥 Burn Scar Segmentation (Prithvi-EO-2.0) Docker Environment"
	@echo ""
	@echo "📋 Environment Commands:"
	@echo "  make gen-env              Generate .env from current user"
	@echo "  make start                First-time setup: gen-env → rebuild → up → shell"
	@echo "  make dev                  Start container and open shell"
	@echo "  make restart              Rebuild and restart"
	@echo "  make shell                Open shell in running container"
	@echo "  make test-env             Verify all dependencies (PyTorch, CUDA, TerraTorch, geo)"
	@echo "  make doctor               Extended health check (test-env + HF cache + fs mounts + VRAM)"
	@echo ""
	@echo "🐳 Docker Commands:"
	@echo "  make build                Build image (with cache)"
	@echo "  make rebuild              Build image (no cache)"
	@echo "  make up                   Start container in background"
	@echo "  make down                 Stop container"
	@echo "  make clean                Stop and remove volumes"
	@echo "  make deepclean            Full cleanup (image + builder cache)"
	@echo "  make status               Show container status"
	@echo "  make logs                 View container logs"
	@echo ""
	@echo "🛰️  Pipeline Commands:"
	@echo "  make preprocess SAFE=<path>        Sentinel-2 SAFE → 6-band GeoTIFF"
	@echo "  make tile                          Tile processed images → 512x512 chips"
	@echo "  make train ARGS='...'              Fine-tune Prithvi model"
	@echo "  make infer CHIPS=<path> ARGS='...' Run inference on chips"
	@echo "  make visualize                     Generate prediction visualizations"
	@echo "  make dataset                       Prepare training dataset"
	@echo "  make pipeline                      Run full pipeline (example_pipeline.sh)"
	@echo ""
	@echo "💡 Quick Start:"
	@echo "  make start               # First-time setup (build + run)"
	@echo "  make doctor              # Check environment readiness"
	@echo ""
	@echo "📚 Documentation: docs/architecture/DOCKER_ENV_REQUIREMENTS_20260302.md"

.PHONY: gen-env start dev restart shell status logs test-env doctor \
        build rebuild up down clean deepclean disk-usage \
        preprocess tile train infer visualize dataset pipeline \
        help
