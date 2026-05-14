#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

python main.py \
  --clients "${CLIENTS:-12}" \
  --dim "${DIM:-8}" \
  --epochs "${EPOCHS:-5}" \
  --clean-samples "${CLEAN_SAMPLES:-96}" \
  --client-samples "${CLIENT_SAMPLES:-32}" \
  --learning-rate "${LEARNING_RATE:-0.01}" \
  --dbscan-eps "${DBSCAN_EPS:-0.9}" \
  --noise-std "${NOISE_STD:-0.1}" \
  --attack-fraction "${ATTACK_FRACTION:-0.2}" \
  --attack-scale "${ATTACK_SCALE:-8.0}" \
  --seed "${SEED:-7}" \
  --plaintext-device "${PLAINTEXT_DEVICE:-cpu}"
