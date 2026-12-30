#!/usr/bin/env bash
# 编码进程只接收本轮训练副本。模型调用结束后由外层独占评测队列。
set -euo pipefail
cd "$(dirname "$0")/.."
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
H=outputs/risk_mvp/hundred_H
PY=.venv/bin/python

if [[ ${1:-} == edit ]]; then
    # 将仓库挂载点替换为编辑副本，不向编码进程暴露历史评测、留出集或 GPU。
    box=(bwrap --die-with-parent --ro-bind / / --proc /proc --dev /dev --tmpfs /tmp)
    for path in "$HOME/.cache" "${CODEX_HOME:-$HOME/.codex}"; do
        [[ ! -d "$path" ]] || box+=(--bind "$path" "$path")
    done
    box+=(--bind "$PWD/$H/editor" "$PWD" --chdir "$PWD")
    # 沿用 E 的 Astra Ultra 配置，视觉及旧任务默认配置不变。
    exec "${box[@]}" -- bash risk_mvp/codex_agent.sh --hundred-e --skip-git-repo-check \
        --sandbox workspace-write \
        "按 AGENTS.md 和 history.json 完成当前一轮抓姿改进。只改进 local.py 的局部抓姿函数并写 notes.txt，可按规则用 STOP 结束。不要启动仿真、训练或访问外部资料。"
fi
[[ $# == 0 ]] || { echo '请直接运行 bash risk_mvp/run_hundred_h.sh'; exit 2; }
mkdir -p "$H"
# 与 G 同时互斥；停止工作须由原 5090 执行者确认，程序不查杀其它进程。
exec 8<outputs/risk_mvp/hundred_G/run.lock
flock -n 8 || { echo 'G 仍在运行。先停止双碗进程，保留 v3 和断点。'; exit 1; }
exec 9>"$H/run.lock"
flock -n 9 || { echo 'hundred-H 已在运行'; exit 1; }
command -v bwrap >/dev/null
command -v codex >/dev/null
git rev-parse HEAD | tee -a "$H/revision.txt"
"$PY" -m pytest -q risk_mvp/tests/test_hundred_h*.py risk_mvp/tests/test_hundred_g_contacts.py 2>&1 | tee "$H/tests.log"
# 按 5090 启动时可用显存分配仿真进程，给图形和模型缓存预留空间。
read -r cpu gpu < <("$PY" - <<'PY'
import os, torch
from risk_mvp.frontend.censor_p import require_5090
require_5090()
free = torch.cuda.mem_get_info(0)[0] / 2**30
cores = len(os.sched_getaffinity(0))
gpu = min(2, max(1, int((free-3) / 3.5)), max(1, cores//2))
print(min(20, max(1,cores-gpu-2)), gpu)
PY
)
"$PY" -u -m risk_mvp.frontend.hundred_h --cpu "${HH_CPU:-$cpu}" --gpu "${HH_GPU:-$gpu}" 2>&1 | tee -a "$H/run.log"
