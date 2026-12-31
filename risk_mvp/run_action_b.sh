#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FRONTEND_HOLDOUT=1
unset FRONTEND_HOLD_K
out=outputs/risk_mvp/action_B
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo 'action-B 已在运行'; exit 1; }
.venv/bin/python -u -m risk_mvp.frontend.action_b "${1:-run}" 2>&1 | tee -a "$out/run.log"
