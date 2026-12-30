#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset FRONTEND_HOLD_K
export FRONTEND_HOLDOUT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
I=outputs/risk_mvp/hundred_I/centered
PY=.venv/bin/python
mkdir -p "$I"
exec 9>"$I/run.lock"
flock -n 9 || { echo "hundred-I 已在运行"; exit 1; }
git rev-parse HEAD | tee -a "$I/revision.txt"
"$PY" -m pytest -q risk_mvp/tests/test_hundred_i.py risk_mvp/tests/test_dataset98.py risk_mvp/tests/test_hundred_h_hold.py 2>&1 | tee "$I/tests.log"
read -r cpu gpu < <("$PY" - <<'PY'
import os, torch
from risk_mvp.frontend.censor_p import require_5090
require_5090()
free = torch.cuda.mem_get_info(0)[0] / 2**30
cores = len(os.sched_getaffinity(0))
gpu = min(8, max(1, int((free-3) / 3.5)), max(1, cores//2))
print(min(16, max(1,cores-gpu-2)), gpu)
PY
)
"$PY" -u -m risk_mvp.frontend.hundred_i run --cpu "${HI_CPU:-$cpu}" --gpu "${HI_GPU:-$gpu}" 2>&1 | tee -a "$I/run.log"
