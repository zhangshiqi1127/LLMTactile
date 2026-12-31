#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset FRONTEND_HOLD_K
export FRONTEND_HOLDOUT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_THREAD_LIMIT=4
root=outputs/risk_mvp/bodex_E
mkdir -p "$root"
exec 9>"$root/run.lock"
flock -n 9 || { echo 'bodex-E 已在运行'; exit 1; }
git rev-parse HEAD | tee -a "$root/revision.txt"
.venv/bin/python -m pytest -q risk_mvp/tests/test_bodex_e.py 2>&1 | tee "$root/tests.log"
args=()
if [[ -n ${BE_JOBS:-} ]]; then args+=(--jobs "$BE_JOBS"); fi
.venv/bin/python -u -m risk_mvp.frontend.bodex_e run "${args[@]}" 2>&1 | tee -a "$root/run.log"
