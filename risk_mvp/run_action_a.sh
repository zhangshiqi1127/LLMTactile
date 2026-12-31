#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ${1:-run} == check-inputs ]]; then
    exec .venv/bin/python -u -m risk_mvp.frontend.action_a check-inputs
fi
out=outputs/risk_mvp/action_A/inputs_v2
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo 'action-A 已在运行'; exit 1; }
.venv/bin/python -u -m risk_mvp.frontend.action_a "${1:-run}" 2>&1 | tee -a "$out/run.log"
