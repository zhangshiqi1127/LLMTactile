# BODex 与 XHand1

## 当前任务

### bodex-E（已同意，BODex 正式测试 39 件共 936 次首抓）

只运行本节。按 [98 件分组](../docs/dataset_98_split.json) 的 39 件测试物体，每件 24 个原摆放，种子 8002。复用 bodex-D 规划版本、D405 和法兰碰撞几何。只读已有 GentleDexGrasp 五指复评结果，不重跑本方法、训练集、验证任务或其他对照。

#### 执行

在已完成 bodex-D 的 5090 上运行。保留本机 bodex_D 的协议、安装件和上游文件，沿用 BODex_api 环境、hundred_D 资产、hundred_L 冻结记录及 robustdexgrasp/ours 的五指复评。核对显卡编号后启动一次。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
E=outputs/risk_mvp/bodex_E
bash risk_mvp/run_bodex_e.sh
```

- 保留 D 的官方右手三指流程、100 个候选、已有筛选和排序、预抓姿态、收紧和位置控制。测试摆放首次生成候选，已有缓存只读复用。不得换手型、加力、调参、挑选成功回合或换候选重试。
- 按用户确认，BODex 读取完整网格和仿真位姿。GentleDexGrasp 使用带噪点云及原视觉先验。摘要保留输入差异。测试物体的原计划仅用于核对摆放，不能提供给 BODex。
- 统一 Genesis、UR7e、XHand 和物性，核对原位置、旋转、质量扰动、摩擦、损伤阈值。重置时将角度转成弧度并回读姿态。大饼干与固定方块同心，鸡蛋使用原托座，软体按刚体。正式任务按本方法的分段时间曲线提起 50 mm，保持两秒。
- 从接近开始独立监测五指。任一指端连续三个 60 Hz 采样超过损伤阈值即判损。提起末至 120 个保持帧均离开桌面及支座，且始终有指端有效承力才算拿稳。无损拿稳需同时未损伤。保持期失效与确认掉落分开解释。
- 每个摆放只允许首抓。无解、路径失败和提前停止均进入分母，中断前的损伤仍计入。运行错误不能作为方法失败填入。日志见 `$E/run.log` 及 `$E/<物体编号>/run.log`。各物体并行，自动按可用显存选择并发。每摆放独立保存，进程退出后原命令续跑，显存不足可用 `BE_JOBS=2 bash risk_mvp/run_bodex_e.sh`。不清已有输出，不自行改代码。仅从完整结果重新汇总可用 `.venv/bin/python -m risk_mvp.frontend.bodex_e report`。

#### 回传

完整结束后核对 39 件共 936 次、其中 28 件 672 次和 11 件 264 次。从两方五指记录复核，比较无损拿稳、损伤、保持期失效，列出未完成原因和逐件结果。只回传摘要和状态。候选、路径、日志、逐帧记录留在 5090。中止或失败只写实际进度与关键错误，登记实际状态，不能把部分结果当作正式成绩。下列命令仅用于完整结束时。

```bash
mkdir -p tmp-latest
cp "$E/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | bodex-E | 完成 | tmp-latest/summary.md | BODex 测试 39 件 936 次首抓，五指记录与轨迹在 outputs/risk_mvp/bodex_E。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "bodex-E 39 件测试物体 936 次首抓摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

## 已完成任务

### bodex-D（已完成，仅补齐 D405 相机与法兰的碰撞几何）

只在原 5090 做苹果、咖啡纸盒、固体胶各三个摆放的验证。种子 7001，沿用 C 的右手三指、抓姿候选、评分、开合与控制、150 mm 提起和判损。不得再运行 A、B、C、其他物体或其他方法。不修改官方逻辑，不增加重试，不按结果调参。

#### 启动

使用原 A 和 C 的资产、环境和 BODex_api。确认 GPU 编号后启动一次。三个物体默认并行。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
D=outputs/risk_mvp/bodex_D
bash risk_mvp/run_bodex_d.sh
```

- 只读提交 378e3c9f 的 `tmp-latest/bodex-C-review/`。逐批校验九个摆放共 891 个有效候选，复制到 D 后重新筛选和规划。生成器关闭，缺数据或版本不匹配时停止，不能重新生成。不要删改 C 的缓存和回传文件。
- 从本机 Genesis 生成的 URDF 读取 D405 碰撞盒及三个独立法兰凸件。cuRobo 规划用安装件内部的碰撞球，同时用原碰撞盒与分件凸包核对预抓、抓取和轨迹各指令帧。提起时只检查桌面，不用原位物体阻挡提起。只处理新增安装件，不能改变原手指筛选、收紧、驱动或加力规则。
- 每个摆放至多执行一次，规划失败、碰撞拦截和无解都计入九次分母。进度见 `$D/run.log` 和 `$D/<物体编号>/run.log`。每个摆放完成后保存，原进程退出后可用原命令续跑。若显存不足可设 `BD_JOBS=2`，不清缓存。其他失败只登记错误，不自行修改代码。仅汇总完整记录可用 `.venv/bin/python -m risk_mvp.frontend.bodex_d report`。

#### 回传

核对九行 C 与 D 的配对结果，保留候选编号、安装件间隙、失败原因、提起超过 100 mm 数、无损拿稳和损伤数。旧成绩直接读取。只回传摘要和状态，其他记录留在 5090。失败或中断按实际进度登记并回传关键错误，不上传旧成绩。完整结束时使用以下命令。

```bash
mkdir -p tmp-latest
cp "$D/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | bodex-D | 完成 | tmp-latest/summary.md | 复用 C 九批候选，仅补齐 D405 和法兰碰撞几何，记录在 outputs/risk_mvp/bodex_D。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "bodex-D 相机与法兰碰撞几何九次首抓摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

### bodex-C（已完成，按 UltraDexGrasp 右手三指流程验证 BODex）

只跑苹果 `ph_apple`、咖啡纸盒 `ph_coffee_box` 和固体胶 `h_glue_stick`。复用 A 的训练种子 7001，各 3 个原摆放，最多 9 次首抓。三件并行，不重跑 A、B，不跑其他物体或方法，不调参。物体和物性与原记录核对。

#### 执行

在原 5090 仓库使用 Bash，保留 A 的逐次结果、网格、BODex_api 和独立 Python 环境。核对显卡编号。下列命令只启动一次。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
C=outputs/risk_mvp/bodex_C
bash risk_mvp/run_bodex_c.sh
```

- 用 [UltraDexGrasp 固定版本](https://github.com/Sage-PhysicalAI/UltraDexGrasp/tree/e0f9784a9bf3030995b635c21ef8621ca3477ea8) 的 `util/bodex_util.py` 和右手规划配置。脚本首次自动下载并校验六个文件，复用原 BODex_api 版本 6072a072 和本机 CUDA 环境。不要升级、替换模型或修改官方库。
- 三件均按官方 `--hand 4`，固体胶也使用三指。输入场景网格、物体位姿及由网格计算的质心和包围盒，每个摆放 100 个候选。旧候选来自带噪凸包、每次 50 个且有两指模式，不能混用。只在 C 本地缓存候选和结果。
- 按官方腕部方向退 100 mm。先检查预抓可达性和环境碰撞，再检查抓取可达性，按与初始末端的位姿距离排序。保留官方指姿、收紧公式、20 Hz 位置控制和 150 mm 提起指令。无解、轨迹失败、提前移动等都计入分母。禁止额外筛选、重试、手调手型、加大手指刚度或接入 PoseCoder、ForceBelief。
- 平台适配沿用 Genesis、UR7e、触觉版 XHand、实际关节限位、默认驱动、原质量与摩擦。使用 BODex_api 自带的 cuRobo 规划接口，按 UR7e 校正安装变换。与原版 SAPIEN、UR5e 的执行条件有差异。提起末物体上升超过 100 mm 单列，再从同一回合记录完整离台两秒且无损的结果，不用旧版成功率作直接对比。
- 每件一个进程，按摆放保存。进度见 `$C/run.log` 和 `$C/<物体编号>/run.log`。只在进程退出且确认显存不足时可用 `BC_JOBS=2 bash risk_mvp/run_bodex_c.sh` 降并发续跑，保留已完成记录。其他错误不自行改代码或降低标准。只汇总已有完整记录可用 `.venv/bin/python -m risk_mvp.frontend.bodex_c report`。

#### 回传

核对 3 件各 3 行、9 个摆放均有结果。只上传摘要和状态。候选、抓姿、执行轨迹、力记录及日志留在 5090，保留 tmp-latest 下其他内容。下列命令仅用于完整结束时。

```bash
mkdir -p tmp-latest
cp "$C/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | bodex-C | 完成 | tmp-latest/summary.md | 右手三指九次首抓复现，完整记录在 outputs/risk_mvp/bodex_C。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "bodex-C 三件物体首抓验证摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

失败或中断时只写实际进度和关键错误，按实际状态登记并上传这两个文件。不要上传上次结果或将部分记录当成完整结果。

### bodex-B（已完成，复用原候选验证新版选姿）

只在原 RTX 5090 执行 B。A 的 9 条首抓记录在本机原目录，直接用于配对。不要重跑 A、重新求解、重新安装或增加其他实验。

| 物体 | 手型 | 原摆放 | 每个摆放的原候选 |
|---|---|---:|---:|
| 苹果 ph_apple | 三指 | 3 | 50 |
| 咖啡纸盒 ph_coffee_box | 三指 | 3 | 50 |
| 固体胶 h_glue_stick | 两指 | 3 | 50 |

固定原训练组种子 7001。只改变选姿，先检查手、腕部相机及连接件碰撞、提前触物和机械臂可达性。每个摆放最多执行一次抓取，无解计失败，分母固定为 9。原手型、摆放、摩擦、质量、损伤判据和位置控制保持不变，不接入 ForceBelief。

#### 执行

在原仓库用 Bash。先确认 5090 编号和空闲显存，按实际编号设置 CUDA_VISIBLE_DEVICES。三个物体并行，每件的三个摆放同批执行。保留其他运行中的工作。

```bash
set -euo pipefail
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_THREAD_LIMIT=4
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
F=outputs/risk_mvp/bodex_B
mkdir -p "$F"
git rev-parse HEAD | tee -a "$F/revision.txt"
"$PY" -u -m risk_mvp.frontend.bodex_b run --jobs 3 2>&1 | tee -a "$F/run.log"
```

- 入口校验 3 份原始候选的 SHA-256 和 9 条旧结果。日志里的 `bodex_a worker` 是共用的执行程序，只读取旧候选，运行新版选姿。
- 原文件在 `outputs/risk_mvp/bodex_xhand/<手型>/<物体>/7001_3/`，手型目录是 `tripod` 或 `pinch`。新版计划、排除原因、坐标核验和结果写入各自的 `screened/`。日志和对比摘要在 `outputs/risk_mvp/bodex_B/`。
- 若中断，保留已完成物体，原命令会复用完整结果。仅重新汇总用 `.venv/bin/python -m risk_mvp.frontend.bodex_b report`。缺旧数据、校验失败或执行报错时，不修改代码、不补跑旧组，不上传残缺的成功率。

#### 回传

成功后核对 9 行配对明细，旧组拿稳 1、碰桌失败 4、压坏 3、合拢失联 1。只回传 B 的对比摘要和一行状态，保留 `tmp-latest/bodex-A/`，不上传逐帧记录和日志。

```bash
mkdir -p tmp-latest
cp outputs/risk_mvp/bodex_B/summary.md tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | bodex-B | 完成 | tmp-latest/summary.md | 已完成三件物体九个摆放的首抓配对，原始记录留在 5090。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "bodex-B 新旧选姿的九次首抓配对" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

失败时只把失败步骤、错误和已完成数写入共用摘要，追加失败状态后提交这两个文件。不要复制旧摘要。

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
