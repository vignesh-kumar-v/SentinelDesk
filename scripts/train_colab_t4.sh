#!/usr/bin/env bash
# Colab Tesla T4 (16 GB VRAM) training runner for SentinelDesk (Qwen/Qwen3-1.7B).
#
# Usage (from repo root on a Colab T4 runtime):
#   bash scripts/train_colab_t4.sh
#
# Optional env overrides:
#   BASE_MODEL=Qwen/Qwen3-1.7B
#   MAX_TRAIN_SAMPLES=8000     # 0 = all 37,358 real training turns
#   MAX_VAL_SAMPLES=600
#   EPOCHS=2
#   LR=2e-4
#   LORA_R=16
#   OUT_DIR=artifacts/sft_qwen3_1.7b
#   DRIVE_OUT=/content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b

set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-1.7B}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-8000}"
MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-600}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-2e-4}"
LORA_R="${LORA_R:-16}"
OUT_DIR="${OUT_DIR:-artifacts/sft_qwen3_1.7b}"
DRIVE_OUT="${DRIVE_OUT:-}"

echo "==> Checking GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "==> Installing sentineldesk into current Colab Python"
python3 -m pip install -q --no-build-isolation -e .

if [[ ! -f data/real/tickets.jsonl || ! -f data/real/policies.jsonl ]]; then
  echo "==> Downloading & ingesting 100% real dataset (ABCD + Doc2Dial)"
  python3 -m sentineldesk.cli ingest-real-data
else
  echo "==> Using existing data/real/ dataset"
fi

echo "==> Starting Stage 1 SFT (fp16 base + fp32 LoRA r=${LORA_R}, grad checkpointing)"
python3 -m sentineldesk.cli train-sft \
  --base-model "${BASE_MODEL}" \
  --tickets-path data/real/tickets.jsonl \
  --policies-path data/real/policies.jsonl \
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
