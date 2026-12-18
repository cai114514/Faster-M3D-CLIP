#!/usr/bin/env bash
# Reproduce the frozen RBA benchmark & verification for Faster-M3D-CLIP.
#
# Usage:
#   ASSETS=/path/to/m3d_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh [time|check|final]
#
# Expected layout under $ASSETS:
#   $ASSETS/env/bin/python                      (Python 3.11 + PyTorch 2.8.0+cu128 + monai 1.3.2 + transformers 4.44.2)
#   $ASSETS/data/M3D_Cap/M3D_Cap_subset.json
#   $ASSETS/data/M3D_Cap_npy/ct_quizze/
#   $ASSETS/models/bert-base-uncased/
set -euo pipefail

MODE="${1:-check}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ASSETS:?Please set ASSETS=/path/to/m3d_assets}"

WORK_DIR="${WORK_DIR:-${REPO_ROOT}/repro_ws}"
REF_COMMIT="63e72005a2304eda74579870239bfc7b04b0edae"
OPT_REF="${OPT_REF:-rba-final-verified}"

mkdir -p "${WORK_DIR}/targets"

# 1. Materialize reference (upstream 63e72005) and candidate (rba-final-verified / ff5ea8d) trees
if [ ! -d "${WORK_DIR}/targets/reference/.git" ]; then
  git clone --no-checkout "${REPO_ROOT}" "${WORK_DIR}/targets/reference"
  git -C "${WORK_DIR}/targets/reference" checkout --detach "${REF_COMMIT}"
fi

if [ ! -d "${WORK_DIR}/m3d/.git" ]; then
  git clone --no-checkout "${REPO_ROOT}" "${WORK_DIR}/m3d"
  git -C "${WORK_DIR}/m3d" checkout --detach "${OPT_REF}"
fi

# 2. Copy frozen judge & calibration assets from rba/ into workspace root.
# NOTE: rba/bench/bench.py uses Path(__file__).resolve().parent.parent as ROOT,
# so bench/ must be a real directory inside WORK_DIR (not a symlink back to
# REPO_ROOT/rba, which would make bench.py look for <repo>/rba/targets/reference).
for d in bench numerics task; do
  if [ -L "${WORK_DIR}/${d}" ]; then
    echo "[reproduce] ERROR: ${WORK_DIR}/${d} is a legacy symlink from an older run." >&2
    echo "[reproduce] Please remove it or run with a fresh WORK_DIR=/path/to/new_ws." >&2
    exit 1
  fi
  mkdir -p "${WORK_DIR}/${d}"
  cp -a "${REPO_ROOT}/rba/${d}/." "${WORK_DIR}/${d}/"
done
cp -f "${REPO_ROOT}/rba/configs/r5_coord.json" "${WORK_DIR}/r5_coord.json"

# Ensure the committed M3D_Cap_subset.json split is installed under $ASSETS/data/M3D_Cap/
if [ ! -f "${ASSETS}/data/M3D_Cap/M3D_Cap_subset.json" ] && [ -f "${REPO_ROOT}/rba/data/M3D_Cap_subset.json" ]; then
  mkdir -p "${ASSETS}/data/M3D_Cap"
  cp -f "${REPO_ROOT}/rba/data/M3D_Cap_subset.json" "${ASSETS}/data/M3D_Cap/M3D_Cap_subset.json"
fi

PYTHON="${ASSETS}/env/bin/python"
export ASSETS

cd "${WORK_DIR}"
echo "[reproduce] WORK_DIR=${WORK_DIR}"
echo "[reproduce] ASSETS=${ASSETS}"
echo "[reproduce] MODE=${MODE}"

case "${MODE}" in
  time)
    "${PYTHON}" bench/bench.py time --tree m3d --config r5_coord.json --out runs/repro_time
    ;;
  check)
    "${PYTHON}" bench/bench.py check --tree m3d --config r5_coord.json --out runs/repro_check
    ;;
  final)
    touch "${WORK_DIR}/task/final-evaluation"
    trap 'mv -f "${WORK_DIR}/task/final-evaluation" "${WORK_DIR}/task/.final-evaluation.done" 2>/dev/null || true' EXIT
    "${PYTHON}" bench/bench.py check --final --tree m3d --config r5_coord.json --out runs/repro_final
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected: time | check | final)" >&2
    exit 1
    ;;
esac
