# 给编码 agent 的说明：让抓取程序会选抓姿（任务 pose-select-A）

你在一台装有 Genesis 仿真的机器上工作（仓库根目录就是当前目录，Python 用 `.venv/bin/python`）。现在的抓取程序对每个物体只给**一个**抓姿。你的任务是让它**给出多个候选抓姿，估计每个抓姿拿住物体需要多大的指尖力，选最省力的那个**。

抓取的阶段（靠近 → 下降 → 合拢 → 提起 5 cm → 保持 2 秒）是固定的。

**目标**：用小力也能拿住。每个物体在三档力（k = 2、4、8）下各测一遍，成绩是三档的平均拿住率。抓姿越省力，小力档拿住得越多。规则要按形状判断，能用到没见过的物体上：最后的主要标准是留出物体（你看不到）。

## 你要写的东西

**只改 `risk_mvp/frontend/policy.py`**。开始时它是上一轮的程序。改完要有三个函数：

- `candidates(obs)`：返回 `[(计划, 所需力), ...]`，4 到 8 个。
  - 候选之间要真的不同：手腕朝向、接触位置（高低、左右）或施力手指的组合。`check` 命令把手腕移动超过 10 mm、转动超过 15°、或施力手指不同算作不同，每个物体平均至少要有 3 个不同的。形状允许时，应同时有两指和三指的候选。
  - 所需力：**受力最大的那根手指**要用的法向力，以物体重量为单位（1 表示等于物体的重量）；拿不住写 `float('inf')`。用受力最大的那根手指，是因为只要一根手指超过物体的损坏阈值，物体就坏了。
- `plan(obs)`：返回 `candidates(obs)` 里所需力最小的计划（相同时取第一个）。`check` 命令会核对。所以想让程序选别的抓姿，要改所需力的估计，不能在 `plan()` 里另加规则。
- `retry(obs, report)`：第一次失败且物体没动时调用，可以改用下一个候选。

接口的完整定义见 `risk_mvp/frontend/api.py` 开头。`obs` 只有带噪声的点云、中心和高度。**你不知道是哪个物体，也不知道质量和摩擦**。比较同一个物体的抓姿不需要知道质量。

## 所需力怎么估计

`risk_mvp/frontend/grasp_need.py` 是起点，策略可以 import 它：

```python
from risk_mvp.frontend import kin
from risk_mvp.frontend.grasp_need import plan_need, grasp_need, centroid
r = kin.check(obs, plan)           # 预测的接触点和法向，不进仿真
need = plan_need(obs, plan, r)     # 受力平衡求出的最小的"最大指尖力"；预测碰不到或撞桌时是 inf
```

它只算理想的受力平衡：接触点取手指刚碰到时的位置，不考虑合拢时物体转动、接触点误差和手指压力的偏差。已知只看几何的指标（`eps`、`lift_ratio`）在同一物体内基本分不出好坏（AUC 约 0.5）。所以**不要直接相信它**，要用仿真核对，再把它改准。例如：
- 把手的位置随机移动几毫米算几次，取较差的结果，淘汰对误差敏感的抓姿；
- 两指连线没有经过重心上方、合拢时手指先后碰到的时间差大，都会让物体转动，应加大所需力；
- 用 `rank` 的结果找出估计错的是哪一类形状、哪一类抓姿，针对这一类改。

修正必须是按形状或接触几何的通用规则，不能按物体调。

## 力

力由评价器给，计划里的 `forces` 不起作用，不用设置。拇指的力 = max(0.25 N, k × 质量 × g / (2 × 摩擦))，其他手指按手型的固定比例。以前的默认 2 N 没有了：它掩盖了哪个抓姿更省力，也会把薄而轻的物体夹转、夹飞。评价不判压坏。

## 命令

评价一律通过 `pose_select.py`，不要直接用 `dataset52.py`、`eval_stages.py`（它们给的力不同）。

```bash
S="risk_mvp/frontend/pose_select.py"; D=outputs/risk_mvp/frontend/dev; POL=risk_mvp/frontend/policy.py
# 三档力各跑一遍，结果在 $D/runNN/summary.txt（最差的物体排在最前）
.venv/bin/python $S sweep -- --policy $POL --split train --seed 0 --layouts 12 --objects <id> <id> --out $D/runNN
# 只跑一档
.venv/bin/python $S dev -- run --policy $POL --split train --hold-k 4 --layouts 12 --objects <id> --out $D/oneNN
# 为什么掉
.venv/bin/python $S diag -- run --policy $POL --seed 0 --hold-k 4 --objects <id> --out $D/diagNN
.venv/bin/python $S diag -- report --out $D/diagNN/report a=$D/diagNN
# 不进仿真：候选个数、差别、plan() 是否真的选了最省力的、用时
.venv/bin/python $S check --policy $POL --obs outputs/risk_mvp/frontend/obs_train_seed0.pkl
# 选得对不对：每个候选都实际抓一遍，再和估计的所需力比
for i in 0 1 2 3; do .venv/bin/python $S sweep --pick $i -- --policy $POL --split train --seed 0 --layouts 12 --objects <id> <id> --out $D/candNN_$i; done
.venv/bin/python $S rank --runs $D/candNN_{0,1,2,3} --out $D/rankNN
```

`rank` 给出：`agree`（两个候选仿真结果不同时，所需力较小的那个确实更好的比例，50% 等于瞎猜）、选中的拿住率、随机选的拿住率、每次都选对时能达到的拿住率。**`random` 到 `best possible` 之间就是选对抓姿能带来的好处**：两者接近，说明候选不够好或不够不同；`picked` 不比 `random` 高，说明所需力估计得不准。候选多于 4 个时，`rank` 至少要包含经常被选中的那些；某个物体的候选没有那么多时，多出来的编号会报错并记为没有成绩，不影响其他候选。

一次完整的 `sweep`（33 个物体、24 个摆放、三档）约 25 分钟，平时只跑相关物体、12 个摆放。`candidates()` 每次最好在 2 秒以内。

## 步骤

1. 先读：`outputs/risk_mvp/frontend/train_objects.txt`（33 个训练物体的大小和质量）、基线 `$D/run00_start/summary.txt`（种子 0）和 `run01_start/summary.txt`（种子 1）、上一轮的笔记 `outputs/risk_mvp/frontend/agent_notes_52B.md`、`kin.py` 开头的说明。
2. 写出 `candidates`。**第一个候选用现在程序的抓姿**，这样不会丢掉已有的能力；再加不同的抓姿。用 `check` 检查。
3. 在 8 到 10 个形状不同的训练物体上跑 `rank`，看候选够不够好，再看选得对不对。
4. 按结果改候选或改所需力的估计，重复。先改影响物体最多的一类。
5. **确认一个改动**：种子 0 和 1 各跑一次完整的 `sweep`（24 个摆放）。两个种子合起来，三档平均的拿住率提高才保留；任何一个物体都不能比开始的程序低 15 个百分点以上。
6. 每轮在 `outputs/risk_mvp/frontend/agent_notes.md` 末尾加一行：改了什么、为什么、三档平均拿住率、种子和摆放数、`rank` 的 `agree`。

**必须处理单片薯片（`ph_crisps`）。** 它重约 2 g、很薄，三档力都是 0.25 N。上一轮的程序是在 2 N 下调的，没有在小力下练过。它放在桌上一个 5 cm 方块的顶上，凸面朝上，`obs` 里看不到方块，`kin` 把最低测量点当支撑面，手可以低于方块顶面但不能撞到方块。手碰到方块不记成"撞桌"。为它写的规则也要覆盖至少一个别的薄物体。

## 防止过拟合

1. 规则只能依赖形状和接触几何，不要用只为一个物体调的阈值。
2. 每个形状分支至少覆盖两个训练物体。用 `outputs/risk_mvp/frontend/obs_train_seed0.pkl` 统计，笔记最后列出每个分支触发的物体。
3. 程序不能认物体，也不能按物体改所需力。

## 规则

- 只改 `policy.py`，不要改其他任何文件，也不要安装新的包。临时脚本放在 `outputs/risk_mvp/frontend/` 下。结束后会检查 git diff，改了其他文件，这次结果作废。
- **不要跑留出物体，也不要查找它们是哪些**：不要设置 `FRONTEND_HOLDOUT`，不要用 `eval` 命令；不要读 `docs/dataset_*split.json`、`dataset_release/`、`tasks_5090/`、`tmp-grasp-results/`、`tmp-censor-results/`、`outputs/risk_mvp/dataset52_*/`、`outputs/risk_mvp/censor_*/`、`outputs/risk_mvp/pose_select_A/`、`outputs/risk_mvp/task_logs_*/`、`dataset52.py` 和它的测试。
- 只用种子 0 和 1。不要加 `--damage`、`--hold`。
- 策略不能读文件（`kin` 读机器人模型除外）、不能联网、不能调用大模型。
- 不要利用仿真的漏洞，例如让手穿进物体。
- 截止时间写在给你的指令里，到点就停。**可以提前停**：薯片已经处理过，并且连续 3 轮改动都没有让三档平均拿住率提高，就不用等到截止时间。停之前确保 `policy.py` 是在两个种子上验证过的最好版本，完整 `sweep` 的结果放在 `$D/final`（种子 0）和 `$D/final_seed1`，`check` 没有问题。
- 笔记末尾写总结：候选怎么生成、所需力怎么估计、`rank` 的结果、每个训练物体两个种子的三档平均拿住率、薯片的结果和试过什么、没解决的物体和原因。

## 已知的事实

- 仿真里每个物体按凸包算碰撞：杯子、餐盒是实心块，不能捏杯壁。
- 拇指和食指指尖之间最大约 149 mm，张开到最大约 172 mm。
- `kin` 对低矮物体偏乐观，常漏报撞桌和没碰到，`gap_table_m` 要留余量。
- 每个物体每档 24 个摆放，拿住率的随机误差约 ±10 个百分点；33 个物体合计约 ±2。
