# BODex 与 XHand1

## 当前任务

### bodex-A（已同意，仅安装和快速验证）

在原 RTX 5090 上安装 BODex_api，验证坐标转换和 Genesis 抓取执行。只用新版 60 件训练组内的三件，苹果、咖啡纸盒用右手三指，固体胶用拇指和食指。每件 3 个随机摆放，种子 7001，最多 9 次首抓。每个摆放的一批候选一次求解，只执行一次，不重试、不选最好成绩、不跑其他方法或留出集。

- 两种手型各用在指定物体，不交叉跑。BODex 只接收带噪点云，按预抓、抓取、收紧顺序执行关节位置控制。沿用当前手部 μ 1.0、物体 μ、关闭抗扭与滚动以及持续力判损。不调用 Astra、PoseCoder 或 ForceBelief。
- 核验两份 URDF 中的腕和参与抓取的手指末节。预抓和抓取时，坐标转换最大偏差超过 0.5 mm 或 0.1° 则停止该物体的执行，保留 frames.json。另报 Genesis 实际到位偏差。后者包含 IK、控制跟踪与物理接触影响。无解样本留在分母，未收敛候选单独标记。不可把求解器收敛当成抓取成功。

#### 安装和执行

原 5090 仓库使用 bash。确认 GPU 编号与可用显存，保留正在进行的其他任务和原有 .venv。只在 outputs/bodex 安装独立依赖，使用机器上已有的 Conda 或 Miniforge。复用原 hundred 网格。以下各段成功后再执行依赖步骤。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
F=outputs/risk_mvp/bodex_A
mkdir -p "$F"
git rev-parse HEAD | tee -a "$F/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_THREAD_LIMIT=4
export BODEX_SRC="$PWD/outputs/bodex/BODex_api"
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' &&
bash risk_mvp/setup_bodex.sh 2>&1 | tee -a "$F/install.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_bodex_{xhand,a}.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.bodex_a run --jobs 3 2>&1 | tee -a "$F/run.log"
```

默认三件并行，每件的三个摆放同批执行。显存有限时改用 --jobs 2 或 1。安装脚本会复用已通过检查的环境。中断后按原参数续跑，完整结果和候选会复用。单件日志在 $F/物体编号.log。仅重新汇总可用 `"$PY" -m risk_mvp.frontend.bodex_a report`。失败时不改代码、不重跑已完成抓取，说明失败步骤与关键错误。

#### 回传

成功时核对 3 件、9 个摆放，检查逐件收敛、坐标偏差、实际到位、合拢接触、拿稳、压坏和失败原因。若没有有效候选，应标明无法判定坐标或执行效果。仅更新共用摘要和状态，详细记录、日志、缓存和环境保留在 5090。失败或中止时不要复制旧摘要，在 tmp-latest/summary.md 写本次失败步骤、关键错误和已完成数，按实际情况改写状态。

```bash
mkdir -p tmp-latest
cp "$F/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | bodex-A | 完成 | tmp-latest/summary.md | 仅三件训练物体，坐标与首抓检查，原始数据留在 5090。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "bodex-A 坐标与首抓验证摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```
