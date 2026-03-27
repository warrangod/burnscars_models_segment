#!/usr/bin/env bash
# ==============================================================================
# process_training_bands.sh
# Generate 6-band + TCI rasters for all training scenes.
#
# Usage:
#   cd /fs1/tor_project/burnscars_models_sugarcane
#   bash /fs1/tor_project/burnscars_models_segment/scripts/process_training_bands.sh
#
# NOTE: Must run from the sugarcane project directory where `make process`
#       and `make process-province` are available.
# ==============================================================================

set -euo pipefail

VI="b2 b3 b4 b8a b11 b12 tci omni_scl"

# Track pass/fail
PASSED=0
FAILED=0
FAILED_LIST=""

run_tile() {
    local tile="$1"
    local date="$2"
    echo ""
    echo "============================================================"
    echo "[TILE] TILE=${tile} DATE=${date} VI=\"${VI}\""
    echo "============================================================"
    if make process TILE="${tile}" DATE="${date}" VI="${VI}"; then
        PASSED=$((PASSED + 1))
    else
        FAILED=$((FAILED + 1))
        FAILED_LIST="${FAILED_LIST}\n  TILE=${tile} DATE=${date}"
    fi
}

run_province() {
    local province="$1"
    local date="$2"
    echo ""
    echo "============================================================"
    echo "[PROVINCE] PROVINCE=${province} DATE=${date} VI=\"${VI}\""
    echo "============================================================"
    if make process-province PROVINCE="${province}" DATE="${date}" VI="${VI}"; then
        PASSED=$((PASSED + 1))
    else
        FAILED=$((FAILED + 1))
        FAILED_LIST="${FAILED_LIST}\n  PROVINCE=${province} DATE=${date}"
    fi
}

echo "======================================================================"
echo " Burn Scars Training Data - Band Processing"
echo " Total: 21 processing jobs (14 tile + 7 province)"
echo " Bands: ${VI}"
echo " Started: $(date)"
echo "======================================================================"

# ------------------------------------------------------------------
# Group A: Tile-Level Processing (14 jobs)
# ------------------------------------------------------------------

# --- T47PRS (4 dates) ---
run_tile T47PRS 2025-01-25   # GW2B/AOI-30, R1/T47PRS_20250120_20250125_1, Negative x5
run_tile T47PRS 2025-02-14   # GW2B/AOI-31, R1/…214_1, R2/…214_2, W2B/T47PRS-Feb14
run_tile T47PRS 2026-01-30   # R2/T47PRS_20260125_20260130_1
run_tile T47PRS 2026-02-09   # R2/T47PRS_20260204_20260209_1

# --- T47PRT (2 dates) ---
run_tile T47PRT 2025-02-09   # W2B/W2B-47PRT-Feb25
run_tile T47PRT 2025-03-16   # W2B/W2B-47PRT-Mar25

# --- T47QRU (2 dates) ---
run_tile T47QRU 2025-12-31   # R1/T47QRU_20251226_20251231_1
run_tile T47QRU 2026-01-02   # R3/Khonkaen_20251230_20260102

# --- T47QRV (2 dates) ---
run_tile T47QRV 2025-12-26   # R1/T47QRV_…226_1, R1/T47QRV_…226_2
run_tile T47QRV 2026-01-25   # R1/T47QRV_…125_1, R2/T47QRV_…125_2

# --- T48PTB (1 date) ---
run_tile T48PTB 2025-03-25   # GW2B/AOI-32

# --- T48QTD (1 date) ---
run_tile T48QTD 2025-12-16   # R2/T48QTD_20251203_20251216_1

# --- T48QUD (2 dates) ---
run_tile T48QUD 2025-12-23   # R2/T48QUD_20251208_20251223_1
run_tile T48QUD 2025-12-28   # Negative/T48QUD_…228_1, …228_2

# ------------------------------------------------------------------
# Group B: Province-Level Processing (7 jobs)
# ------------------------------------------------------------------

# --- KHON_KAEN (2 dates) ---
run_province KHON_KAEN 2026-01-05   # R3/Khonkaen_20260102_20260105
run_province KHON_KAEN 2026-02-04   # R3/Khonkaen_20260201_20260204

# --- PHETCHABUN (1 date) ---
run_province PHETCHABUN 2026-01-15  # R3/Phetchabun_20260110_20260115

# --- SAKAEO (2 dates) ---
run_province SAKAEO 2026-01-05      # R3/SAKAEO_20260102_20260105
run_province SAKAEO 2026-02-04      # R3/SAKAEO_20260201_20260204

# --- SARABURI (2 dates) ---
run_province SARABURI 2026-01-15    # R3/SARABURI_20260112_20260115
run_province SARABURI 2026-02-04    # R3/SARABURI_20260130_20260204

# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------
echo ""
echo "======================================================================"
echo " DONE: $(date)"
echo " Passed: ${PASSED} / $((PASSED + FAILED))"
echo " Failed: ${FAILED}"
if [ "${FAILED}" -gt 0 ]; then
    echo -e " Failed jobs:${FAILED_LIST}"
fi
echo "======================================================================"
