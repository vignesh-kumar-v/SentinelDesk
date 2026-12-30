#!/usr/bin/env bash
# Populate SentinelDesk's 100% real dataset (ABCD + Doc2Dial) directly into Google Drive
# so Colab T4 training runs can read it immediately without re-downloading.
#
# Usage on Colab (after mounting Drive at /content/drive/MyDrive):
#   bash scripts/prepare_data_gdrive.sh
#
# Usage with a custom Drive path:
#   DRIVE_DATA_DIR=/content/drive/MyDrive/SentinelDesk/data/real bash scripts/prepare_data_gdrive.sh

set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/SentinelDesk}"
DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-${DRIVE_ROOT}/data/real}"
DRIVE_REPORT_PATH="${DRIVE_REPORT_PATH:-${DRIVE_ROOT}/reports/real_dataset_report.json}"

echo "==> Installing sentineldesk into current Python"
python3 -m pip install -q --no-build-isolation -e .

if [[ -d /content/drive/MyDrive ]]; then
  echo "==> Detected Colab Google Drive mount -> writing directly to ${DRIVE_DATA_DIR}"
  mkdir -p "${DRIVE_DATA_DIR}" "$(dirname "${DRIVE_REPORT_PATH}")"
  python3 -m sentineldesk.cli ingest-real-data \
    --out-dir "${DRIVE_DATA_DIR}" \
    --report-path "${DRIVE_REPORT_PATH}"
  echo "==> Dataset ready in Google Drive:"
  ls -lh "${DRIVE_DATA_DIR}/policies.jsonl" "${DRIVE_DATA_DIR}/tickets.jsonl" "${DRIVE_REPORT_PATH}"
elif [[ -n "${SD_GDRIVE_DATA_DIR:-}" ]]; then
  echo "==> Using SD_GDRIVE_DATA_DIR=${SD_GDRIVE_DATA_DIR}"
  mkdir -p "${SD_GDRIVE_DATA_DIR}"
  python3 -m sentineldesk.cli ingest-real-data \
    --out-dir "${SD_GDRIVE_DATA_DIR}" \
    --report-path "${SD_GDRIVE_DATA_DIR}/real_dataset_report.json"
else
  echo "==> No local /content/drive/MyDrive mount detected; writing to data/real and uploading via gdrive CLI"
  python3 -m sentineldesk.cli ingest-real-data \
    --out-dir data/real \
    --report-path reports/real_dataset_report.json \
    --upload-gdrive
fi
