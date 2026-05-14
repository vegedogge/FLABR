#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-flabr-crypten}"

echo "[1/5] Checking conda..."
if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniconda or Anaconda first." >&2
  exit 1
fi

echo "[2/5] Creating or updating conda environment: ${ENV_NAME}"
conda env update -n "${ENV_NAME}" -f "${ROOT_DIR}/environment-crypten.yml" --prune

echo "[3/5] Activating environment"
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

echo "[4/5] Verifying Python and package imports"
python - <<'PY'
import importlib.util
mods = ["torch", "crypten", "numpy", "sklearn"]
for mod in mods:
    print(mod, bool(importlib.util.find_spec(mod)))
PY

echo "[5/5] Static compile check"
python -m py_compile "${ROOT_DIR}/client.py" "${ROOT_DIR}/mpc_nodes.py" "${ROOT_DIR}/main_server.py" "${ROOT_DIR}/main.py"

echo "Bootstrap completed."
echo "Next:"
echo "  conda activate ${ENV_NAME}"
echo "  cd ${ROOT_DIR}"
echo "  bash run_experiment.sh"
