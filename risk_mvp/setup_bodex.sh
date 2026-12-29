#!/usr/bin/env bash
# 在 RTX 5090 上安装独立求解器。不修改 Genesis 的 Python 环境，不运行抓取。
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/outputs/bodex"
src="$root/BODex_api"
prefix="$root/env"
rev=6072a07202f0306254284a87ebfb42b0efc82599
unset PYTHONPATH
export PYTHONNOUSERSITE=1
mkdir -p "$root"
if ! command -v conda >/dev/null; then
    for home in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda; do
        if [[ -x "$home/bin/conda" ]]; then
            export PATH="$home/bin:$PATH"
            break
        fi
    done
fi
command -v conda >/dev/null || { echo "需要 5090 机器上的 Conda 或 Miniforge"; exit 1; }
if [[ ! -d "$src/.git" ]]; then
    git init -q "$src"
    git -C "$src" remote add origin https://github.com/yangsizhe/BODex_api.git
fi
if ! git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$src" fetch --depth=1 origin "$rev"
    git -C "$src" checkout --detach "$rev"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$rev" || { echo "BODex_api 版本不符，请核对 $src"; exit 1; }
if [[ ! -x "$prefix/bin/python" ]]; then
    conda create -y -p "$prefix" --override-channels -c conda-forge python=3.11 pip \
        libcoal=3.0.1 libboost-devel eigen=3 assimp octomap qhull \
        gcc_linux-64=13 gxx_linux-64=13 cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-cccl=12.8
fi
set +u
eval "$(conda shell.bash hook)"
conda activate "$prefix"
set -u
export CPATH="$prefix/targets/x86_64-linux/include:$prefix/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$prefix/targets/x86_64-linux/lib:$prefix/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CUDA_HOME="$prefix" TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS="${MAX_JOBS:-2}"
export LD_LIBRARY_PATH="$prefix/lib:$prefix/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
check_install() {
    python - <<'PYTHON'
import importlib
import torch
if not torch.cuda.is_available() or "RTX 5090" not in torch.cuda.get_device_name(0):
    raise SystemExit("需要 RTX 5090")
for lib in ("lbfgs_step", "kinematics_fused", "line_search", "tensor_step", "geom"):
    importlib.import_module("bodex.curobolib." + lib + "_cu_bodex")
from bodex.wrap.reacher.grasp_solver import GraspSolver, GraspSolverConfig
import coal_openmp_wrapper, torch_scatter
print("BODex_api", torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
PYTHON
}
if [[ -f "$root/ready.txt" ]] && [[ "$(cat "$root/ready.txt")" == "$rev" ]] && check_install; then
    exit 0
fi
python -m pip install 'setuptools<81' setuptools_scm wheel ninja 'pybind11<3' 'numpy==1.26.4' plyfile 'warp-lang==1.8.1'
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-index 'torch-scatter==2.1.2+pt27cu128' -f 'https://data.pyg.org/whl/torch-2.7.0+cu128.html'
python -m pip install --no-build-isolation -e "$src" 'numpy==1.26.4' 'warp-lang==1.8.1' 'trimesh>=4,<5'
# 在独立构建目录使用 C++17，保留上游仓库原样。
mkdir -p "$root/coal"
{ echo '#include <omp.h>'; cat "$src/src/bodex/geom/cpp/coal_parallel.cpp"; } > "$root/coal/coal_parallel.cpp"
sed 's/-std=c++11/-std=c++17/' "$src/src/bodex/geom/cpp/setup.py" > "$root/coal/setup.py"
LDFLAGS="-Wl,-rpath,$prefix/lib" python -m pip install --no-build-isolation "$root/coal"
check_install
echo "$rev" > "$root/ready.txt"
