#!/usr/bin/env bash
# Colab Tesla T4 (16 GB VRAM) training runner for SentinelDesk (Qwen/Qwen3-1.7B).
# Automatically reads the real dataset from Google Drive when mounted at
# /content/drive/MyDrive/SentinelDesk/data/real and backs up checkpoints to Drive.
#
# Usage (from repo root on a Colab T4 runtime):
#   bash scripts/train_colab_t4.sh
#
# Optional env overrides:
#   BASE_MODEL=Qwen/Qwen3-1.7B
#   DRIVE_DATA_DIR=/content/drive/MyDrive/SentinelDesk/data/real
#   DRIVE_OUT=/content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b
#   MAX_TRAIN_SAMPLES=8000     # 0 = all 37,358 real training turns
#   MAX_VAL_SAMPLES=600
#   EPOCHS=2
#   LR=2e-4
#   LORA_R=16
#   OUT_DIR=artifacts/sft_qwen3_1.7b

set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-1.7B}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-8000}"
MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-600}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-2e-4}"
LORA_R="${LORA_R:-16}"
OUT_DIR="${OUT_DIR:-artifacts/sft_qwen3_1.7b}"

if [[ -d /content/drive/MyDrive ]]; then
  DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-/content/drive/MyDrive/SentinelDesk/data/real}"
  DRIVE_OUT="${DRIVE_OUT:-/content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b}"
else
  DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-}"
  DRIVE_OUT="${DRIVE_OUT:-}"
fi

echo "==> Checking GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "==> Installing sentineldesk into current Colab Python"
python3 -m pip install -q --no-build-isolation -e .

if [[ -n "${DRIVE_DATA_DIR}" && -f "${DRIVE_DATA_DIR}/tickets.jsonl" && -f "${DRIVE_DATA_DIR}/policies.jsonl" ]]; then
  DATA_DIR="${DRIVE_DATA_DIR}"
  echo "==> Using pre-built real dataset from Google Drive: ${DATA_DIR}"
elif [[ -f data/real/tickets.jsonl && -f data/real/policies.jsonl ]]; then
  DATA_DIR="data/real"
  echo "==> Using local data/real/ dataset"
else
  DATA_DIR="${DRIVE_DATA_DIR:-data/real}"
  echo "==> Dataset not found; downloading & ingesting into ${DATA_DIR}"
  python3 -m sentineldesk.cli ingest-real-data --out-dir "${DATA_DIR}"
fi

echo "==> Starting Stage 1 SFT (fp16 base + fp32 LoRA r=${LORA_R}, grad checkpointing)"
python3 -m sentineldesk.cli train-sft \
  --base-model "${BASE_MODEL}" \
  --tickets-path "${DATA_DIR}/tickets.jsonl" \
  --policies-path "${DATA_DIR}/policies.jsonl" \
  --out-dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" \
  --batch-size 1 \
  --grad-accum 16 \
  --lr "${LR}" \
  --max-train-samples "${MAX_TRAIN_SAMPLES}" \
  --max-val-samples "${MAX_VAL_SAMPLES}" \
  --max-prompt-tokens 2048 \
  --max-response-tokens 320 \
  --use-lora \
  --lora-r "${LORA_R}" \
  --lora-alpha "$((LORA_R * 2))" \
  --gradient-checkpointing \
  --eval-every 100 \
  --dtype auto

if [[ -n "${DRIVE_OUT}" ]]; then
  echo "==> Backing up checkpoint & history to ${DRIVE_OUT}"
  mkdir -p "${DRIVE_OUT}"
  cp -r "${OUT_DIR}"/* "${DRIVE_OUT}/"
fi

echo "==> Done! Merged HF checkpoint saved at ${OUT_DIR}/checkpoint"
