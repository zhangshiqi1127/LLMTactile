#!/usr/bin/env bash
# 断点续跑。旧复评目录由 replay 单独写入，测试从冻结好的学生权重开始。
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset FRONTEND_HOLDOUT
out=outputs/risk_mvp/robustdexgrasp
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo '已有训练进程'; exit 1; }
module=risk_mvp.baselines.robustdexgrasp
stage=init
trap 'printf "%s %s\n" "$(date -u +%FT%TZ)" "$stage" > "$out/error.txt"' ERR
for method in rdg rdg_d; do
    for part in teacher student; do
        stage="$method/$part"
        echo "$(date -u +%FT%TZ) $stage" | tee -a "$out/stages.log"
        .venv/bin/python -u -m "$module.train" "$method" "$part" >> "$out/${method}_${part}.log" 2>&1
    done
    stage="$method/test"
    echo "$(date -u +%FT%TZ) $stage" | tee -a "$out/stages.log"
    FRONTEND_HOLDOUT=1 .venv/bin/python -u -m "$module.evaluate" "$method" >> "$out/${method}_test.log" 2>&1
done
stage=report
FRONTEND_HOLDOUT=1 .venv/bin/python -u -m "$module.report"
echo "$(date -u +%FT%TZ) 完成" | tee -a "$out/stages.log"
