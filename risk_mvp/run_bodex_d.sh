#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_THREAD_LIMIT=4
root=outputs/risk_mvp/bodex_D
mkdir -p "$root"
exec 9>"$root/run.lock"
flock -n 9 || { echo 'bodex-D 已在运行'; exit 1; }
git rev-parse HEAD | tee -a "$root/revision.txt"
.venv/bin/python -m pytest -q risk_mvp/tests/test_bodex_d.py 2>&1 | tee "$root/tests.log"
.venv/bin/python -u -m risk_mvp.frontend.bodex_d run --jobs "${BD_JOBS:-3}" 2>&1 | tee -a "$root/run.log"
