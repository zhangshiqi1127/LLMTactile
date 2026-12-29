# 指尖接触对照

## 当前任务

### contact-B（用户已同意，待 RTX 5090 执行）

**只跑方案 A 的 192 次首抓。直接读取 contact-A 的两个 off 批次，禁止重跑 off、on 或其他实验。** 不训练、不调用 Astra。若原 contact-A 还在运行，不要在运行目录中途切换代码。

- 脚本先找 outputs/risk_mvp/contact_A，再找 tmp-contact-A-results/contact_A。只读 protocol.json 及 test/off、train/off 的 results.json、picks.json、contact.json。若两处都不完整或设置不匹配，停止并报告缺失文件，禁止补跑。只上传 contact_B，不动原结果目录。
- 测试组为满瓶、半瓶、充电器、鸡蛋，训练组为灯泡、铝饮料罐、折叠伞、梨。沿用 8001 / 7001 和每件 24 个布局，Full 仅首次，持续力判损。保留原冻结抓姿、固定 k、ForceBelief、滑动摩擦清单、损伤阈值及原鸡蛋托。两组均关闭抗扭与滚动。
- 方案 A 把 XHand 手端固定为 1.0，物体保持原 μ。引擎取两侧最大值。旧 off 整个机器人按物体 μ 设置，新组只设置手部，机械臂维持场景默认。梨两组接触 μ 均为 1.430，按用户要求保留在 8 件总结果中，另列实际接触 μ 改变的 7 件，只汇总已有记录。两种水瓶分别计分，不能外推到百件全体。

#### 运行

沿用 contact-A 的 Genesis 环境和网格，在同一 bash 会话分步执行。确认 5090 编号及可用显存后设置 CUDA_VISIBLE_DEVICES。默认四进程并行，每件独立落盘。显存不足可降低 --jobs，仍用同一目录续跑，不删结果。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
F=outputs/risk_mvp/contact_B
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090()); import genesis as gs; print(gs.__version__)' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_contact_b.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.contact_b run --jobs 4 2>&1 | tee -a "$F/terminal.log"
```

每件通过配对检查后写 done.txt。进度见 worker_*.log。仅重新生成汇总时使用 `"$PY" -m risk_mvp.frontend.contact_b report`。配对出错时不调参、不改代码，不汇报有效对比。

#### 回传

核对 summary.txt、metrics.json、192 行数据的 pairs.csv 和八份 signals.npz。报告 8 件总体、分组和逐物体的成功率变化、提起失稳、压坏、挽回与退步。确认上传内容无私人日志或无关暂存文件。失败或中止时改写状态与说明，仅上传已有结果。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | contact-B | 完成 | tmp-contact-B-results/contact_B | 只新增方案 A 的 192 次首抓，与 contact-A/off 配对，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
NPZ=1 DEST=tmp-contact-B-results bash risk_mvp/share.sh "$F"
```

## 历史任务（不执行）

### contact-A（原对照，禁止重跑）

仅跑两组 Full 首次抓取，比较指尖抗扭与滚动摩擦同时关闭和同时开启。不训练、不调用 Astra、不单跑任一开关，不启动其他任务。

- 从 hundred-A 原训练和测试组分别选提起失稳次数最多的三件，另加梨和鸡蛋。训练组为灯泡、铝饮料罐、折叠伞、梨。测试组为满瓶、半瓶、充电器、鸡蛋。两种装量共用瓶型，分别计分。按历史失败选样，结论只适用于这批难例。
- off 和 on 都用最新百件清单重新跑。梨 μ=1.430、鸡蛋 μ=0.280，满瓶损伤区间 25–55 N，半瓶 15–35 N。沿用原鸡蛋托。仅复用经过哈希核对的网格、冻结抓姿和 ForceBelief 预测，保留原始固定 k、10% 控制余量、持续力判损。控制器 μ 仍为需求计算 0.8、分力 0.5。环境滑动摩擦两组均按物体设置。
- on 仅给五根手指末节设置抗扭 0.005 m、滚动 0.0001 m。off 同时关掉两项，系数为零。每件 24 个相同摆放，测试种子 8001，训练种子 7001。两组共 384 次，禁止重试。
- 逐帧保存手腕坐标下的物体位置与旋转、接触、法向力和切向力。逐条检查抓姿、布局、真实损伤阈值及力控边界。不能将旧成绩充当关闭组。

#### 运行

在原 5090 仓库同一 bash 会话中执行，保留 outputs/risk_mvp/hundred/assets 和原 52 件网格。按实际空闲 5090 编号设置 CUDA_VISIBLE_DEVICES。若安装的 Genesis 不支持以下接口，使用仓库 Genesis 的兼容环境，重新检查，不能跳过开关检测或换 CPU。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
F=outputs/risk_mvp/contact_A
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090()); import genesis as gs; from genesis.engine.solvers.rigid.rigid_solver import RigidSolver; print(gs.__version__); gs.options.RigidOptions(enable_torsional_friction=True, enable_rolling_friction=True, noslip_iterations=5); assert all(hasattr(RigidSolver, op+"_geoms_friction_"+kind) for op in ("set","get") for kind in ("torsional","rolling"))' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_{contact_a,fingertip_contact,floor_c}.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.contact_a run 2>&1 | tee -a "$F/terminal.log"
```

按 test/off、test/on、train/off、train/on 顺序执行。各批有独立 run.log，完成后写 done.txt。中断后同一版本运行原命令续跑。失败时不自行改代码，保留已有结果并报告。配对失败不发布成功率结论。

#### 回传

核对 summary.txt、metrics.json、192 行数据的 pairs.csv 和四份 signals.npz。报告各物体、两组和总体的首抓成功率、变化百分点、提起失稳、压坏、挽回、退步、新增损伤和求解失败数。检查日志是否有求解或接口警告。检查暂存区只含本任务，失败时改写下方状态和说明。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | contact-A | 完成 | tmp-contact-A-results/contact_A | 8 件难例最新参数，指尖抗扭及滚动摩擦关闭与开启，192 对首抓，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
NPZ=1 DEST=tmp-contact-A-results bash risk_mvp/share.sh "$F"
```
