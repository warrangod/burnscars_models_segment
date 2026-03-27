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

# Tile: large GeoTIFFs → 256x256 chips (128px overlap = 50%)
tile:
	@echo "✂️  Tiling processed images to 256x256 chips (128px overlap)..."
	docker compose run --rm $(SERVICE) python src/tiling.py \
		--input_pattern "data/processed/*_6bands.tif" \
		--output_dir data/chips \
		--chip_size 256 \
		--overlap 128 $(ARGS)

# Re-split manifests: chip-level stratified by category
resplit:
	@echo "🔀 Re-splitting manifests (chip-level stratified)..."
	docker compose run --rm $(SERVICE) python -m src.resplit_manifests $(ARGS)

# Convert manifests to split files (no training)
splits:
	@echo "📋 Converting manifests to split files..."
	docker compose run --rm $(SERVICE) python -m src.train --splits-only $(ARGS)

# Train: fine-tune Prithvi model via TerraTorch Python API
# Usage: make train
#        make train ARGS='--skip-validation'
train:
	@echo "🏋️  Training Prithvi model via TerraTorch..."
	docker compose run --rm $(SERVICE) python -m src.train $(ARGS)

# Evaluate: run terratorch test on best checkpoint
# Usage: make evaluate CKPT=outputs/training/checkpoints/best.ckpt
evaluate:
	@if [ -z "$(CKPT)" ]; then \
		echo "❌ Please provide CKPT parameter"; \
		echo "Usage: make evaluate CKPT=outputs/training/checkpoints/best.ckpt"; \
		exit 1; \
	fi
	@echo "📊 Running TerraTorch test evaluation..."
	docker compose run --rm $(SERVICE) terratorch test \
		-c configs/terratorch_burnscars_cli.yaml \
		--ckpt_path "$(CKPT)" $(ARGS)

# Evaluate with detailed report (JSON + confusion matrix + per-sample CSV)
# Usage: make evaluate-report CKPT=outputs/training/checkpoints/best.ckpt
evaluate-report:
	@if [ -z "$(CKPT)" ]; then \
		echo "❌ Please provide CKPT parameter"; \
		echo "Usage: make evaluate-report CKPT=outputs/training/checkpoints/best.ckpt"; \
		exit 1; \
	fi
	@echo "📊 Generating evaluation report..."
	docker compose run --rm $(SERVICE) python -m src.evaluate \
		--config configs/terratorch_burnscars.yaml \
		--manifest data/manifests/test.csv \
		--checkpoint "$(CKPT)" \
		--output outputs/evaluation $(ARGS)

# Evaluate golden survey datasets using shapefile ground truth
# Usage: make evaluate-golden
#        make evaluate-golden ARGS='--burn-field burn_stage --verbose'
evaluate-golden:
	@echo "📊 Evaluating golden survey datasets..."
	docker compose run --rm $(SERVICE) python -m src.evaluate_golden_survey \
		--predictions-dir outputs/predictions \
		--golden-dir data/golden-survey-datasets \
		--output-dir outputs/evaluation_golden_survey $(ARGS)

# Full training pipeline: train + evaluate
# Usage: make train-pipeline
train-pipeline: train
	@echo "✅ Training complete. Run 'make evaluate-report CKPT=<path>' for evaluation."

# TensorBoard: monitor training metrics in browser
# Usage: make tensorboard
#        make tensorboard PORT=6006
#        make tensorboard LOGDIR=outputs/training/logs
tensorboard:
	@echo "📊 Starting TensorBoard on port $(or $(PORT),6006)..."
	@echo "🌐 Open http://localhost:$(or $(PORT),6006)/ in your browser"
	docker compose run --rm -p $(or $(PORT),6006):6006 $(SERVICE) tensorboard --logdir $(or $(LOGDIR),outputs/training/logs) --host 0.0.0.0 --port 6006

# Check training logs availability
check-logs:
	@echo "📁 Checking training logs..."
	@ls -la outputs/training/logs/ 2>/dev/null || echo "❌ No logs directory found"
	@find outputs/training/logs/ -name "events.out.tfevents.*" 2>/dev/null | head -5 || echo "❌ No TensorBoard event files found (run training first)"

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

# Verify: plot chip RGB/NDVI vs label for visual QA
# Usage: make verify
#        make verify ARGS='--mode ndvi --n 12'
verify:
	@echo "Verifying chip-label alignment..."
	docker compose run --rm $(SERVICE) python src/verify_chips.py \
		--chips_dir data/chips \
		--labels_dir data/labels \
		--output outputs/verify_chips.png $(ARGS)

# Dataset: prepare training dataset (discover scenes → extract bands → chip)
# Usage: make dataset
#        make dataset ARGS='--overwrite --verbose'
#        make dataset ARGS='--chip_size 512 --min_burn_pixels 5'
dataset:
	@echo "📦 Preparing training dataset (Sentinel-2 → chips)..."
	docker compose run --rm $(SERVICE) python -m src.dataset_preparation \
		--input_dir  data/raw/change-detection \
		--output_dir data \
		--chip_size  256 \
		--overlap    128 \
		--min_valid_pixels 0.5 \
		--min_burn_pixels  10 \
		--train_ratio 0.70 \
		--val_ratio   0.15 \
		--seed 42 \
		$(ARGS)

# Process golden survey datasets: extract bands → chip → sample → add to manifests
# Usage: make process-golden
#        make process-golden ARGS='--sample-ratio 0.3 --verbose'
process-golden:
	@echo "🏅 Processing golden survey datasets..."
	docker compose run --rm $(SERVICE) python -m src.process_golden_survey \
		--golden-dir data/golden-survey-datasets \
		--verbose $(ARGS)

# Dataset dry-run: discover scenes + check SAFE availability (no extraction)
dataset-dry-run:
	@echo "🔍 Dry-run: discovering scenes + checking SAFE availability..."
	docker compose run --rm $(SERVICE) python src/dry_run.py


# Predict: AOI + date → Sentinel-2 retrieval → inference → prediction rasters
# Usage: make predict AOI=path/to/aoi.shp DATE=2026-02-04 CKPT=path/to/checkpoint.ckpt
#        make predict AOI=... DATE=... CKPT=... THRESHOLD=0.4 OVERLAP=128
predict:
	@if [ -z "$(AOI)" ] || [ -z "$(DATE)" ] || [ -z "$(CKPT)" ]; then \
		echo "❌ Please provide AOI, DATE, and CKPT parameters"; \
		echo "Usage: make predict AOI=path/to/aoi.shp DATE=2026-02-04 CKPT=path/to/checkpoint.ckpt"; \
		exit 1; \
	fi
	@echo "🔥 Running prediction pipeline: AOI=$(AOI) DATE=$(DATE)"
	docker compose run --rm $(SERVICE) python -m src.predict \
		--aoi $(AOI) \
		--date $(DATE) \
		--checkpoint $(CKPT) \
		--output outputs/predictions \
		--threshold $(or $(THRESHOLD),0.5) \
		--overlap $(or $(OVERLAP),256) \
		--device cuda \
		--verbose $(ARGS)

# Full pipeline: preprocess → tile → infer
pipeline:
	@echo "🔄 Running full pipeline via example_pipeline.sh..."
	docker compose run --rm $(SERVICE) bash example_pipeline.sh

# Predict from separate band files (no intermediate chip files)
# Usage: make predict-from-bands BANDS_DIR=/fs6/sugarcane_burn_scars/demo-v2/processing/KHON_KAEN/2026-02-04 CKPT=outputs/training/logs/version_11/checkpoints/burnscars-epoch=60-val_loss=0.0000.ckpt
#        make predict-from-bands BANDS_DIR=... CKPT=... OUTPUT=outputs/predictions/my_area CHIP_SIZE=256 OVERLAP=128 THRESHOLD=0.5
# Note: /fs1-/fs8 paths are auto-converted to /workspaces/fs1-/workspaces/fs8 for Docker
predict-from-bands:
	@if [ -z "$(BANDS_DIR)" ] || [ -z "$(CKPT)" ]; then \
		echo "❌ Please provide BANDS_DIR and CKPT parameters"; \
		echo "Usage: make predict-from-bands BANDS_DIR=/path/to/bands CKPT=path/to/checkpoint.ckpt"; \
		exit 1; \
	fi
	@# Convert host paths to Docker paths (/fs1-/fs8 -> /workspaces/fs1-/workspaces/fs8)
	@DOCKER_BANDS_DIR=$$(echo "$(BANDS_DIR)" | sed 's|^/fs\([1-8]\)|/workspaces/fs\1|'); \
	DOCKER_OUTPUT=$$(echo "$(or $(OUTPUT),outputs/predictions/from_bands)" | sed 's|^/fs\([1-8]\)|/workspaces/fs\1|'); \
	echo "🔥 Running prediction from separate band files"; \
	echo "  Bands host path: $(BANDS_DIR)"; \
	echo "  Bands docker path: $$DOCKER_BANDS_DIR"; \
	echo "  Output host path: $(or $(OUTPUT),outputs/predictions/from_bands)"; \
	echo "  Output docker path: $$DOCKER_OUTPUT"; \
	docker compose run --rm $(SERVICE) python -m src.predict_from_bands \
		--bands-dir $$DOCKER_BANDS_DIR \
		--checkpoint $(CKPT) \
		--output $$DOCKER_OUTPUT \
		--chip-size $(or $(CHIP_SIZE),256) \
		--overlap $(or $(OVERLAP),128) \
		--threshold $(or $(THRESHOLD),0.5) \
		--device cuda \
		--batch-size $(or $(BATCH_SIZE),64) \
		$(ARGS)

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
	@echo "  make tile                          Tile processed images → 256x256 chips"
	@echo "  make splits                        Convert manifests to split files"
	@echo "  make train                         Fine-tune Prithvi model via TerraTorch"
	@echo "  make tensorboard [PORT=6006]       Start TensorBoard to monitor training"
	@echo "  make check-logs                    Check if training logs exist"
	@echo "  make evaluate CKPT=<path>          Run TerraTorch test evaluation"
	@echo "  make evaluate-report CKPT=<path>   Generate detailed evaluation report"
	@echo "  make evaluate-golden ARGS='...'    Evaluate golden survey datasets using shapefile GT"
	@echo "  make train-pipeline                Train + evaluate (full pipeline)"
	@echo "  make predict AOI=<shp> DATE=<YYYY-MM-DD> CKPT=<path>  End-to-end prediction"
	@echo "  make predict-from-bands BANDS_DIR=<path> CKPT=<path>  Prediction from separate band files"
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
        preprocess tile resplit splits train evaluate evaluate-report evaluate-golden train-pipeline tensorboard check-logs \
        infer visualize verify dataset predict predict-from-bands pipeline \
        help
