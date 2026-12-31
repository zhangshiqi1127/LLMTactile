#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_THREAD_LIMIT=4
if [[ ${1:-run} == run ]]; then
    echo "旧版 oneshot-A 已暂停。请查阅 tasks_5090/TASK_oneshot.md。" >&2
    exit 1
fi
OUT=outputs/risk_mvp/oneshot_A
if [[ ${1:-} == generate ]]; then
    # 只开放空白工作目录和编码入口，不提供已有程序、评测数据和修改反馈。
    box=(bwrap --die-with-parent --ro-bind / / --proc /proc --dev /dev --tmpfs /tmp)
    for path in "$HOME/.cache" "${CODEX_HOME:-$HOME/.codex}"; do
        [[ ! -d "$path" ]] || box+=(--bind "$path" "$path")
    done
    box+=(--bind "$PWD/$OUT/editor" "$PWD" --chdir "$PWD")
    exec "${box[@]}" -- bash risk_mvp/codex_agent.sh --hundred-e --skip-git-repo-check \
        --ephemeral --sandbox read-only --output-schema schema.json --output-last-message reply.json \
        -- "$(cat risk_mvp/frontend/AGENT_oneshot_a.md)"
fi
if [[ ${1:-} == plan ]]; then
    # 新进程只有运行库、手部几何、接口和匿名测量值。评测器不导入生成的代码。
    box=(bwrap --die-with-parent --unshare-all --new-session --clearenv --proc /proc --dev /dev --tmpfs /tmp)
    for path in /usr /lib /lib64 /bin /etc/ld.so.cache "$2" "$3"; do
        [[ ! -e "$path" ]] || box+=(--ro-bind "$path" "$path")
    done
    exec "${box[@]}" --ro-bind "$PWD/$OUT/box" /work \
        --ro-bind "$PWD/ur7e_xhand_sim/sources/xhand" /work/ur7e_xhand_sim/sources/xhand \
        --setenv HOME /tmp --setenv PATH /usr/bin:/bin --setenv PYTHONHASHSEED 0 \
        --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --setenv MKL_NUM_THREADS 1 \
        --chdir /work -- "$2/bin/python" -B /work/oneshot_pose.py
fi
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || { echo 'oneshot-A 已在运行'; exit 1; }
export FRONTEND_HOLDOUT=1
.venv/bin/python -u -m risk_mvp.frontend.oneshot_a "${1:-run}" 2>&1 | tee -a "$OUT/run.log"
