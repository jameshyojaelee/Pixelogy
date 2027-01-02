#!/usr/bin/env bash
# =============================================================================
# Pixelogy OmniCell-V2 (pixelogy-omni-cell-v2, MIT) — Slurm GPU Training Job
#
# Target cluster : Generic Slurm GPU partition (1x GPU, 8 CPUs, 64 GB RAM, 6h)
# Data root      : ${PIXELOGY_DATA_ROOT:-./data}
# Output root    : ${PIXELOGY_OUT_DIR:-./outputs}
#
# IMPORTANT: Review the resource request below before submitting manually:
#   mkdir -p outputs/logs
#   PIXELOGY_DATA_ROOT=/path/to/datasets sbatch scripts/training/submit_omni_cell_v2_slurm.sh
# =============================================================================

#SBATCH --job-name=pixelogy-omni-cell-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/logs/omni_cell_v2_%j.out
#SBATCH --error=outputs/logs/omni_cell_v2_%j.err

set -euo pipefail

# Resolve repository root reliably whether invoked via sbatch or directly.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${PIXELOGY_REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

DATA_ROOT="${PIXELOGY_DATA_ROOT:-${REPO_ROOT}/data}"
OUT_ROOT="${PIXELOGY_OUT_DIR:-${REPO_ROOT}/outputs}"
RUN_TAG="${PIXELOGY_RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)_job${SLURM_JOB_ID:-local}}"
RUN_OUT_DIR="${OUT_ROOT}/${RUN_TAG}"

# Allow override via PIXELOGY_PYTHON; otherwise default to python3 on PATH.
PYTHON_BIN="${PIXELOGY_PYTHON:-$(command -v python3)}"

mkdir -p "${OUT_ROOT}/logs" "${RUN_OUT_DIR}"

LOCAL_TMP="${TMPDIR:-/tmp}/omni_cell_v2_${SLURM_JOB_ID:-$$}"
mkdir -p "${LOCAL_TMP}"
cleanup() {
  rm -rf "${LOCAL_TMP}"
}
trap cleanup EXIT

export TMPDIR="${LOCAL_TMP}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PIXELOGY_DATA_ROOT="${DATA_ROOT}"
export PIXELOGY_OUT_DIR="${RUN_OUT_DIR}"
export PYTHONPATH="${REPO_ROOT}/scripts/training:${PYTHONPATH:-}"

echo "==================================================================="
echo "Pixelogy OmniCell-V2 Training Run"
echo "  Job ID     : ${SLURM_JOB_ID:-interactive}"
echo "  Host       : $(hostname)"
echo "  Started    : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  Repo Root  : ${REPO_ROOT}"
echo "  Python     : ${PYTHON_BIN}"
echo "  Data Root  : ${DATA_ROOT}"
echo "  Output Dir : ${RUN_OUT_DIR}"
echo "==================================================================="

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# Record exact software provenance alongside checkpoints and ONNX exports.
"${PYTHON_BIN}" -m pip freeze > "${RUN_OUT_DIR}/pip_freeze.txt" 2>/dev/null || true
git -C "${REPO_ROOT}" rev-parse HEAD > "${RUN_OUT_DIR}/git_commit.txt" 2>/dev/null || true

# Training hyperparameters (overridable via environment variables).
EPOCHS="${OMNI_EPOCHS:-120}"
SAMPLES_PER_EPOCH="${OMNI_SAMPLES_PER_EPOCH:-2048}"
BATCH_SIZE="${OMNI_BATCH_SIZE:-16}"
CROP_SIZE="${OMNI_CROP_SIZE:-256}"
LR="${OMNI_LR:-1.5e-3}"
WEIGHT_DECAY="${OMNI_WEIGHT_DECAY:-1e-2}"
AMP_MODE="${OMNI_AMP:-bf16}"
WORKERS="${OMNI_WORKERS:-6}"
EVAL_EVERY="${OMNI_EVAL_EVERY:-10}"
MAX_DEEPLIIF="${OMNI_MAX_DEEPLIIF:-1600}"
SEED="${OMNI_SEED:-42}"

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/training/train_omni_cell_v2.py" \
  --data-root "${DATA_ROOT}" \
  --out-dir "${RUN_OUT_DIR}" \
  --epochs "${EPOCHS}" \
  --samples-per-epoch "${SAMPLES_PER_EPOCH}" \
  --batch-size "${BATCH_SIZE}" \
  --crop-size "${CROP_SIZE}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --amp "${AMP_MODE}" \
  --workers "${WORKERS}" \
  --eval-every "${EVAL_EVERY}" \
  --max-deepliif "${MAX_DEEPLIIF}" \
  --seed "${SEED}"

# Update a non-destructive `latest` symlink inside OUT_ROOT for convenience.
ln -sfn "${RUN_OUT_DIR}/pixelogy-omni-cell-v2" "${OUT_ROOT}/pixelogy-omni-cell-v2-latest"

echo "==================================================================="
echo "Completed at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Artifacts written to: ${RUN_OUT_DIR}/pixelogy-omni-cell-v2"
echo "==================================================================="
