#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
K=outputs/risk_mvp/hundred_K
L=outputs/risk_mvp/hundred_L
mkdir -p "$L"
exec 9>"$L/run.lock"
flock -n 9 || { echo 'hundred-L 已在运行'; exit 1; }
flock "$K/run.lock" true
test -s "$K/pose.json" && test -s "$K/summary.md" || { echo 'K 尚未冻结'; exit 1; }
.venv/bin/python -u -m risk_mvp.frontend.hundred_l 2>&1 | tee -a "$L/run.log"
