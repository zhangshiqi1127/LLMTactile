#!/usr/bin/env bash
# 模型和推理强度统一读取 astra_model.py，只有 hundred-E 使用专用设置。
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
prefix=
if [[ ${1:-} == --hundred-e ]]; then
    prefix=POSE_E_
    shift
fi
MODEL=$(sed -n "s/^${prefix}MODEL = '\\(.*\\)'$/\\1/p" "$HERE/astra_model.py")
EFFORT=$(sed -n "s/^${prefix}EFFORT = '\\(.*\\)'$/\\1/p" "$HERE/astra_model.py")
[ -n "$MODEL" ] && [ -n "$EFFORT" ] || { echo "cannot read MODEL / EFFORT from $HERE/astra_model.py"; exit 1; }
echo "codex_agent.sh: model $MODEL, reasoning effort $EFFORT"
exec codex exec --model "$MODEL" -c model_reasoning_effort="\"$EFFORT\"" "$@"
