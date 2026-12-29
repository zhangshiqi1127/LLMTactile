#!/usr/bin/env bash
# 在原 5090 工作区启动或继续 hundred-D。上传由执行者在任务结束后统一处理。
set -euo pipefail
cd "$(dirname "$0")/.."
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export GD_JOBS=${GD_JOBS:-4}
PY=.venv/bin/python
D=outputs/risk_mvp/hundred_D
mkdir -p "$D/logs"
exec 9>"$D/run.lock"
flock -n 9 || { echo 'hundred-D 已在运行'; exit 1; }
git rev-parse HEAD | tee -a "$D/logs/revision.txt"
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" -m pytest -q risk_mvp/tests/test_gentle99.py risk_mvp/tests/test_dataset99.py 2>&1 | tee "$D/logs/tests.log"

# 已有的 98 件直接使用原始缓存。仅当缺少石榴原始文件时调用资产恢复环境。
if [[ ! -f dataset_release/100/assets/sq_pomegranate/visual.glb && ! -f "$D/meshes.json" ]]; then
    ASSET_PY=outputs/.venv-restore/bin/python
    if [[ ! -x "$ASSET_PY" ]]; then
        python3.12 -m venv outputs/.venv-restore
        "$ASSET_PY" -m pip install -r dataset_release/100/requirements-restore.txt
    fi
    "$ASSET_PY" - <<'PY'
import json, sys
sys.path.insert(0, "dataset_release/100")
import restore
row = next(r for r in json.loads((restore.HERE/"manifest.json").read_text())["objects"] if r["id"]=="sq_pomegranate")
restore.restore_squash([row])
restore.check_files(restore.HERE/"assets"/row["id"], row)
PY
fi

gentle_stage() {
    "$PY" -u -m risk_mvp.frontend.gentle99 "$@" 2>&1 | tee -a "$D/logs/$1.log"
}

# workspace-write 的隔离设备目录不含 CUDA。改由外层 bwrap 提供
# 只读仓库和指定写目录，透传 NVIDIA 设备，避免内层再次隔离设备。
gpu_agent() {
    local path
    local -a box=(bwrap --die-with-parent --ro-bind / / --proc /proc --dev /dev --tmpfs /tmp)
    for path in /dev/nvidia[0-9]* /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
        [[ ! -c "$path" ]] || box+=(--dev-bind "$path" "$path")
    done
    mkdir -p "$PWD/ur7e_xhand_sim/generated" "$HOME/.cache"
    for path in "$PWD/$D" "$PWD/ur7e_xhand_sim/generated" "$HOME/.cache" "$HOME/.nv" "${CODEX_HOME:-$HOME/.codex}"; do
        [[ ! -d "$path" ]] || box+=(--bind "$path" "$path")
    done
    "${box[@]}" -- "$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print("开发环境", require_5090())' || return 1
    timeout 375m "${box[@]}" -- bash risk_mvp/codex_agent.sh --sandbox danger-full-access "$@"
}

pose_ready() {
    local dir="$D/pose_dev" version file
    [[ -s "$dir/policy.py" && -s "$dir/notes.txt" ]] || return 1
    version=$(sha256sum "$dir/policy.py" | cut -d' ' -f1)
    [[ -s "$dir/$version.json" ]] || return 1
    for file in "$dir"/*.json; do
        if [[ ${file##*/} =~ ^[0-9a-f]{64}\.json$ && "$file" != "$dir/$version.json" && -s "$file" ]]; then
            return 0
        fi
    done
    return 1
}

develop_pose() {
    if [[ ! -f "$D/pose.json" ]] && { [[ ! -f "$D/pose_dev/agent.done" ]] || ! pose_ready; }; then
        local deadline
        deadline=$(date -d '+360 minutes' '+%F %H:%M')
        gpu_agent \
            "只按 risk_mvp/frontend/AGENT_gentle99.md 从头开发训练组抓姿。已有本次进度就从断点继续。最晚本机时间 $deadline 结束。不要访问留出组或旧策略。" \
            >> "$D/logs/agent.log" 2>&1 || return 1
        pose_ready || {
            echo "抓姿未完成，请看 $D/logs/agent.log"; return 1;
        }
        touch "$D/pose_dev/agent.done"
    fi
    gentle_stage freeze
}

gentle_stage prepare
gentle_stage vision &
vision_pid=$!
pose_status=0
develop_pose || pose_status=$?
# 八档采集只依赖抓姿，视觉查询失败也能保留采集结果。
if [[ $pose_status == 0 ]]; then
    gentle_stage data --pack "${GD_PACK:-8}" || pose_status=$?
fi
vision_status=0
wait "$vision_pid" || vision_status=$?
if ((pose_status || vision_status)); then
    echo "抓姿或采集状态 ${pose_status}，视觉状态 ${vision_status}，保留已完成结果。"
    exit 1
fi
gentle_stage fit --jobs "${GD_FIT_JOBS:-5}"
gentle_stage eval
echo "hundred-D 完成，摘要见 $D/summary.md"
