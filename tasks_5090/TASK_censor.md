# 5090 任务：ForceBelief 线（新物体）

> 本文件放 ForceBelief（CensorBayes + 分配器）的任务。老的风险模型线任务在 `tasks_5090/TASK_risk.md`（不改），抓取线在 `tasks_5090/TASK_grasp.md`。
> **2026-12-15 起仓库不再跟踪 `configs/v1/objaverse_assets/`**（13 个 Objaverse 模型，约 40 MB，提交 f3f3b69）。`git pull` 会把这些文件从工作目录删掉；任务里 pull 之后加一行（同 `TASK_grasp.md`），从上一个提交把它们取回本机（取回后仍不被跟踪）。软体抓取和面包、纸杯、玻璃杯、茶杯、灯泡、鹅蛋都要用它们。
> 编号带 `censor`。结果目录与日志路径见各任务。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务

本轮与抓姿线共用 [hundred-B](TASK_100.md)，仅从该文件启动一次。不要重复执行旧任务。

## 暂停的任务（不要执行）

### 2026-12-23-censor-I：先验只用成败记录来学，重训翻译器，和 censor-G 比

- 发布者：Claude 会话（ForceBelief 线）
- 执行者：5090 上的 agent（或你本人）

#### 目的（不用编码 agent，不问 Astra，不重采数据）

以前翻译器的起点（所有训练物体阈值的中位数和宽度）直接读了仿真里的隐藏阈值。现在改成只用"用了多大力、坏没坏"来估计（`censor_c.py train --prior outcomes`，默认）。用 censor-D 的 8 档数据重训一次，再用 censor-G 的设置跑一遍，看结果有没有变。

离线算过 censor-D 的 288 个阈值：真实中位数 10.7 N、宽度 1.48；只用成败记录算出 9.9 N、1.45。

- 数据、等级、抓取程序、分力器都和 censor-G 一样，只换先验。
- 阈值区间仍是 censor-D 当时的版本，这样才能和 censor-G 直接比。
- 3 个软物体不跑。训练 9 个刚体 + 测试 3 个。

#### 规则

1. 先 `git pull`，严格按顺序执行，输出用 `tee` 写进 `outputs/risk_mvp/task_logs_censor`。某一步失败时**不要修改代码**：记下来，继续其他步骤，最后照常上传。
2. 第 0 步的测试没有全部通过，就停下，上传日志。
3. 不要设置 `FRONTEND_HOLD_K`。
4. 跑完按 `AGENTS.md` 在 `tasks_5090/STATUS.md` 末尾追加一行，再上传。

#### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
unset FRONTEND_HOLD_K
L=outputs/risk_mvp/task_logs_censor; D=outputs/risk_mvp/censor_D; G=outputs/risk_mvp/censor_G; I=outputs/risk_mvp/censor_I; POL=risk_mvp/frontend/policies/agent_AO.py
mkdir -p $L && rm -f $L/* && rm -rf $I && mkdir -p $I
ls $D/data/L*/results.json $D/astra/grades.json $D/astra_numbers.json $G/q_train/results.json $G/q_test/results.json | tee $L/0_inputs.txt   # 12 个都要在
md5sum $POL | tee -a $L/0_inputs.txt                                                                  # a976d4b7...
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py risk_mvp/tests/test_censor_c.py 2>&1 | tail -n 5 | tee $L/0_tests.log

CC="risk_mvp/frontend/censor_c.py"
.venv/bin/python $CC train --data $D/data --grades $D/astra/grades.json --out $I/translator 2>&1 | tee $L/1_train.log
.venv/bin/python $CC props --grades $D/astra/grades.json --belief $I/translator/belief.json --astra-numbers $D/astra_numbers.json --out $I/props 2>&1 | tee $L/2_props.log

RIGID="ph_apple ph_banana ph_chip_tube ph_coffee_box ph_cookie ph_crisps ph_cupcake_box ph_kiwifruit ph_pencil_case"
A="--damage --astra $I/props/translator.json --hold moduleB_fb_q"
FRONTEND_HOLDOUT=0 .venv/bin/python $CC run -- run --policy $POL --split phone_train --objects $RIGID $A --out $I/q_train > $L/3_q_train.log 2>&1 &
FRONTEND_HOLDOUT=1 .venv/bin/python $CC run -- run --policy $POL --split phone_test $A --out $I/q_test > $L/3_q_test.log 2>&1 &
wait
tail -n 2 $L/3_*.log
.venv/bin/python risk_mvp/frontend/phone15.py table --rigid-only --runs old_test=$G/q_test new_test=$I/q_test old_train=$G/q_train new_train=$I/q_train --out $I/table 2>&1 | tee $L/4_table.log
```

某一路报错（比如读 URDF 失败）就用原命令重跑那一路，再重新生成表。

#### 上传

`tmp-censor-results/` 会整个替换，之前的结果一起传：

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-I | 完成 | tmp-censor-results/censor_I | <一句话>" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-results bash risk_mvp/share.sh outputs/risk_mvp/censor_I outputs/risk_mvp/censor_H outputs/risk_mvp/censor_G outputs/risk_mvp/censor_F outputs/risk_mvp/censor_E outputs/risk_mvp/censor_D outputs/risk_mvp/task_logs_censor
```

#### 我会看什么

1. 每个物体的阈值估计和 censor-D 的 `belief.json` 差多少，特别是 3 个测试物体。
2. 拿住、压坏、掉落和 censor-G 比有没有变。

### 2026-12-13-censor-B：把 24 个新的刚性物体加进 CensorBayes 的训练（**已暂停**，不要执行）

> 2026-12-13 用户暂停：先修好抓取（任务 grasp-AB 起），再重新安排。已跑出的中间结果保留在 `outputs/risk_mvp/censor_B`，不要删。暂停时快照只有 21 个训练物体、12 个测试物体可用（8 个新软物体不放，另有 7 个物体拿不到三指接触的快照）。

**和 grasp-AA 同时跑**：AA 只用大约 1/4 显存，这个任务可以在它运行的时候开始，两个任务共用一块 GPU。**不要停 AA，也不要在 AA 的目录里 `git pull`**；本任务在自己的 worktree 里跑。

**做什么**：
- 新物体的隐藏损伤阈值：参数审查文件 `docs/dataset_48_nominal_parameter_review_v8.json` 里的 `damage.scenario_force_N`。
- 区域和 Astra 标签：直接用 censor-A1 的结果（区域编号和 A1 图上一致）。
- 用抓取程序 agent_Z 的抓取做起始快照，再用风险线原来的 `collect.py` 采数据。
- 用 `train_risk.py --data multi --model censorbayes`（和任务 Q 同样的设置）训练。分组按 48 物体的划分，每组的测试物体不参加训练。
- 8 个新的软物体先不放（软体参数还没定，之后做 censor-C）。新的局部易损物体只有普通外观实例，不单独设弱区域。
- 风险线代码一行不改，`censor_b.py` 只在自己的进程里补上新物体。

**准备（worktree）**
```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git fetch github main
git worktree add ../tg-censorB github/main
cd ../tg-censorB
M=~/Documents/ChatGPT/Shiqi/tactile-genesis
ln -s $M/risk_mvp/assets risk_mvp/assets
ln -s $M/docs/dataset_48_nominal_parameter_review_v8.json docs/
mkdir -p outputs/risk_mvp
for d in collect collect_v2 soft_collect_b1 appearance vlm_cues; do ln -s $M/outputs/risk_mvp/$d outputs/risk_mvp/$d; done
```
- 还要链接 AA 的 worktree 链接过的、`git` 里没有的其他东西（机器人和手的模型文件等），做法和 AA 一样。
- `tmp-censor-results/` 里 A1 的结果（`sheets/summary.json`、`vlm/labels.json`）已经在 git 里，第 1 步会把它们复制到 `$B/a1/`。最后上传会覆盖 `tmp-censor-results/`，复制之后就不怕了。
- 以下所有命令都用 `.venv/bin/python`（主目录的 venv：`$M/.venv/bin/python`），日志放 `outputs/risk_mvp/task_logs_censor/`。
```bash
B=outputs/risk_mvp/censor_B
PY=$M/.venv/bin/python
mkdir -p outputs/risk_mvp/task_logs_censor
```

**第 0 步：测试**
```bash
$PY -m pytest -q risk_mvp/tests/test_censor_b.py
```

**第 1 步：准备（阈值、区域、标签）**
```bash
$PY risk_mvp/frontend/censor_b.py prepare --out $B 2>&1 | tee outputs/risk_mvp/task_logs_censor/B1_prepare.log
```
- 每个物体打印：阈值范围、质量，以及 `region_centre_off_surface_mm`（A1 区域中心到仿真物体表面的最大距离）。
- **检查**：`region_centre_off_surface_mm` 都 ≤ 3 mm，说明 A1 的区域和仿真物体在同一个坐标系里。
  - 如果 `damage.scenario_force_N` 解析失败，或者有物体超过 3 mm（`prepare.json` 的 `failed`），**停下，上传日志和 `prepare.json`**。
  - `same_as_recomputed_partition` 只用来记录，不卡流程。

**第 2 步：起始快照（agent_Z 的抓取）**
```bash
$PY risk_mvp/frontend/censor_b.py snap --out $B 2>&1 | tee outputs/risk_mvp/task_logs_censor/B2_snap.log
```
- 每个物体试 12 个摆放，取第一个"闭合结束时拇指、食指、中指都接触物体"的摆放。
- 没有这样摆放的物体会跳过，记在 `$B/snapshots/summary.json` 里（预计宽扁的物体会有几个）。
- 这一步不卡流程，跳过的物体照常往下走。

**第 3 步：采数据**
```bash
$PY risk_mvp/frontend/censor_b.py collect --out $B 2>&1 | tee outputs/risk_mvp/task_logs_censor/B3_collect.log
```
- 参数和风险线默认值一样：每个物体 30 个实例 × 10 次抓取，每批 120 个环境。
- 如果显存不够（AA 在跑），加 `-- --batch-envs 60`。

**第 4 步：训练和评估**
```bash
$PY risk_mvp/frontend/censor_b.py train --out $B 2>&1 | tee outputs/risk_mvp/task_logs_censor/B4_train.log
```
- 老的 16 个物体用它们原来的数据；新的刚性物体用第 3 步的数据。分组和测试物体写在 `$B/groups48.json`。

**上传**
```bash
DEST=tmp-censor-results bash risk_mvp/share.sh outputs/risk_mvp/censor_B outputs/risk_mvp/task_logs_censor
```
- share.sh 会自动跳过 20 MB 以上的文件。

**我会看什么**
- 每组测试物体上，训练出的模型和手写先验（HandPrior，用 Astra 标签）、几个 Bayes 基线比：损伤率和抓住率。特别看新加的测试物体。
- 每个物体的数据量。
- 哪些物体没拿到快照、为什么。
- 和任务 Q（只有老的 16 个物体）比，加了新物体之后老测试物体上的结果有没有变差。

---

## 已完成任务（记录，不要再执行）

### censor-V（已完成）

结果在 `tmp-censor-V-results/censor_V`。留出无损拿住 266/456、压坏 26/456。百件实验沿用 T 的防滑规则。

<details><summary>V 历史任务，不要执行</summary>

**只在原 RTX 5090 上运行。** 只改 T 的防滑需求力估计。复用 T 的 S 先验、固定 20% 分位、10% 控制余量、K 的网格与损伤区间、O02 抓姿和 SOCP。不开滑移收紧，不用 U 的动态分位，不问大模型，不训练网络，不重新采集。

1. 用 K 归档的 33 件训练物体八档力记录，按原种子 2 和观测重建抓姿。只用低一档在提升或保持时失去接触、下一档首次拿住的 397 个摆放。核对各档抓姿相同。O02 仍按原规则选姿，取选中姿态的静态力平衡解 g（最大单指法向力除以物重），不使用排序惩罚项作力值。
2. 对两指和三指分别取“首次拿住的拇指目标力 ÷ (g × 清单质量 × 9.81)”的 70% 分位，沿用 K 的分位数和物体等权规则。忽略无解样本。某手型不足 3 件可用训练物体，或当前抓姿无解时沿用 T。若两种手型均无法校准，停止并报告，不重跑 T。
3. V 的需求力为校准系数 × g × 清单质量 × 9.81，限制在 T 需求力的 0.5 至 2 倍间，最低 0.25 N。起始力和分力器下限均按 T 的原上限截断。实际运行只读观测、预测接触和原质量，不用隐藏阈值或真实摩擦定力。
4. 只跑 V，复用 T 全部 1,248 个摆放。先评留出 19 件（种子 6300，456 次），再评训练 33 件（种子 5300，792 次）。每件 24 次，软体按刚体仿真，按持续力判损，只抓一次。

#### 1. 同步和检查

在 5090 原仓库同一个 bash 会话执行。先确认 GPU 空闲。保留旧网格、输出和本机已有修改。同步冲突、设备不符、测试失败、缺资产或哈希不符时停止依赖步骤，按第 3 步记录，不改代码或换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
V=outputs/risk_mvp/censor_V
mkdir -p "$V"
git rev-parse HEAD | tee -a "$V/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

按实际编号指定唯一一张 RTX 5090，下面以 0 为例。

```bash
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" -m pytest -q risk_mvp/tests/test_censor_t.py risk_mvp/tests/test_censor_v.py | tee "$V/tests.log"
```

#### 2. 运行

```bash
"$PY" -u -m risk_mvp.frontend.censor_v run 2>&1 | tee -a "$V/terminal.log"
```

日志在 `$V/eval/O02_need_alloc_d52_{test,train}/run.log`。逐回合核对 T 的摆放、摩擦、质量、抓姿、判损阈值、原上限和新需求力。配对通过才写 done.txt。临时中断后同一命令续跑，跳过已完成批次；不根据成绩重跑。出错保留日志，不调参，不报不完整的总成绩。仅重做汇总可用 `"$PY" -m risk_mvp.frontend.censor_v report`。

#### 3. 汇报和上传

以 T 为主要对照。查看 scale.json 和 calibration.json，列出两指、三指可用校准物体数、摆放数、系数。查看 T_vs_V.csv 和 summary.txt 末尾，报告留出、训练、全部的首次无损拿住、压坏、掉落、没抓到和增减次数。另报去掉玉米和小食品盒后的 17 件留出物体。

forces.csv 逐次列出新旧需求力、实际下限和结果。重点报告下限升高、降低、未变各多少次，以及各组的成功与压坏变化。fallback 是未变组的子集。确认新规则是否真正改变了目标力。列出茄子、梨、纸杯蛋糕、饼干纸盒、小食品盒、玉米的变化。metrics.csv 的新增和减少列相对 K。记录求解警告和失败次数。

按实际情况改写下面状态及说明，失败也记录。检查日志不含个人信息和凭证。只替换 V 专用目录。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-V | 完成 | tmp-censor-V-results/censor_V | 1248 回合配对通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-V-results bash risk_mvp/share.sh "$V"
```

</details>


### censor-U（已完成）

结果在 `tmp-censor-U-results/censor_U`。留出无损拿住 265/456、压坏 31/456，全部无损拿住 758/1248、压坏 70/1248。下一轮用 T 作为对照。

<details><summary>U 历史任务，不要执行</summary>

**只在 RTX 5090 原仓库运行。** 检验 S 的五个模型对同一物体的预测分歧，能否帮助决定指尖力上限。只跑 U，复用 T 归档。O02、S 的先验和风险惩罚、K 的防滑系数和原网格、SOCP 分力器、10% 控制余量与真实判损条件不变。不开滑移收紧、不重试、不问 Astra、不训练。

1. 只读取本机自行训练的 `outputs/risk_mvp/censor_S/translator.pt`。缺失或无法复现 S 时停下，不下载、替换或重训。按 S 的相同编码前向计算每个成员的损伤阈值中位数。分歧为五个对数中位数的标准差，和单个物体的预测分布宽度分开记录。
2. 用 33 件训练物体的分歧作为参照。分歧排名 p 为严格小于该分歧的比例加上相等比例的一半。每件物体的分位数固定为 0.30 − 0.20 × p。中间位置为 T 的 20%，分歧越大越保守，上限取 min(25 N, 0.9 × S 对应分位数的力)。不使用留出物体结果或真实阈值定力。caps.csv 记录每件的五个预测、分歧、分位数和两版上限。
3. 按 T 的原摆放和种子配对。每件 24 次，先留出 19 件（6300，456 次），再训练 33 件（5300，792 次），合计 1248 次。软体按刚体仿真，按持续力判损。

#### 1. 同步和检查

在 5090 原仓库同一个 bash 会话执行。先确认 GPU 空闲。保留旧网格、输出和本机已有修改。同步冲突、设备不符、测试失败、缺资产或哈希不符时停止依赖步骤，按第 3 步记录，不改代码或换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
U=outputs/risk_mvp/censor_U
mkdir -p "$U"
git rev-parse HEAD | tee -a "$U/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

按实际编号指定唯一一张 RTX 5090，下面以 0 为例。

```bash
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" -m pytest -q risk_mvp/tests/test_censor_t.py risk_mvp/tests/test_censor_u.py | tee "$U/tests.log"
```

#### 2. 运行

```bash
"$PY" -u -m risk_mvp.frontend.censor_u run 2>&1 | tee -a "$U/terminal.log"
```

日志在 `$U/eval/O02_need_alloc_d52_{test,train}/run.log`。每批逐回合核对 K 的摆放、摩擦、质量、抓姿、判损阈值、防滑需求和预留 10% 后的上限。配对通过才写 done.txt。临时中断后同一命令续跑，跳过已完成批次；不根据成绩重跑。出错保留日志，不调参，不报不完整的总成绩。仅重做汇总可用 `"$PY" -m risk_mvp.frontend.censor_u report`。

#### 3. 汇报和上传

以 T 为主要对照，查看 T_vs_U.csv 和 summary.txt 末尾，报告留出、训练、全部的成功、压坏、掉落和未抓到。列出新增和失去的成功、避免和新增的损伤。另看不含玉米和小食品盒的其余 17 件。metrics.csv 里的增减相对 K。

分开报告训练和留出两个划分中，分歧较大（分位数低于 20%）和其余物体两组。比较 T 原来的上限超过仿真阈值的比例（cap_above_threshold 除以 n）和压坏率，检验分歧是否真能提示风险。再检查 U 是否改善，列出玉米、小食品盒、茄子、纸杯蛋糕、饼干纸盒和退化最大的物体。只在汇总时用真实阈值分析，不根据结果改参数。记录求解警告和失败次数。

按实际状态修改下面的说明，失败也记录，不上传模型权重、个人信息或凭证。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-U | 完成 | tmp-censor-U-results/censor_U | 1248 回合配对通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-U-results bash risk_mvp/share.sh "$U"
```

</details>


### censor-T（已完成）

结果在 `tmp-censor-T-results/censor_T`。留出集首次无损拿住 268/456，压坏 32/456。全部首次无损拿住 762/1248，压坏 68/1248。其余 17 件留出物体共拿住 233/408。

<details><summary>T 历史任务，不要执行</summary>

**仅在 RTX 5090 上运行。** 用 S 的材质和结构先验替换 R 采用的 P 先验，看首次无损拿住率和压坏率如何变化。只跑 T，直接复用 K、R 原始记录。保留冻结的 O02、K 的网格和判损清单、同一套防滑系数与 SOCP 分力器。每指上限为 min(25 N, 0.9 × S 预测的 20% 分位)。损伤阈值不变，不使用真实阈值定力，不启用滑移收紧，不重试。不问 Astra，不重训。

复用 R 全部 1,248 个摆放。先评 19 件留出物体（种子 6300，456 次），再评 33 件训练物体（种子 5300，792 次）。每件 24 次。软体按刚体仿真，按持续力判损。核对每次抓姿、摆放、质量、摩擦、判损阈值、防滑需求和新上限。保留 K 当时的新版草莓网格与网球区间。

#### 1. 同步和检查

在 5090 原仓库同一个 bash 会话执行。先确认 GPU 空闲。保留旧网格、输出和本机已有修改。同步冲突、设备不符、测试失败、缺资产或哈希不符时停止依赖步骤，按第 3 步记录，不改代码或换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
T=outputs/risk_mvp/censor_T
mkdir -p "$T"
git rev-parse HEAD | tee -a "$T/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

按实际编号指定唯一一张 RTX 5090，下面以 0 为例。

```bash
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" -m pytest -q risk_mvp/tests/test_censor_q.py risk_mvp/tests/test_censor_r.py risk_mvp/tests/test_censor_t.py | tee "$T/tests.log"
```

#### 2. 运行

```bash
"$PY" -u -m risk_mvp.frontend.censor_t run 2>&1 | tee -a "$T/terminal.log"
```

日志在 `$T/eval/O02_need_alloc_d52_{test,train}/run.log`。每批逐回合核对 K 的摆放、摩擦、质量、抓姿、判损阈值、防滑需求和预留 10% 后的上限。配对通过才写 done.txt。临时中断后同一命令续跑，跳过已完成批次；不根据成绩重跑。出错保留日志，不调参，不报不完整的总成绩。仅重做汇总可用 `"$PY" -m risk_mvp.frontend.censor_t report`。

#### 3. 汇报和上传

- 以 R 为主要对照，读 R_vs_T.csv 和 summary.txt 末尾。分留出、训练、全部报告无损拿住、压坏、掉落、未抓到的次数和比例。分别统计新增成功、原成功转失败、新增压坏和避免压坏。
- test_other17 是去掉玉米和小食品盒的另外 17 件留出物体，作为补充分析。单列玉米、小食品盒、梨、茄子、饼干纸盒、纸杯蛋糕、彩椒和退化最多的物体。
- metrics.csv 和 pairs.csv 同时提供 K、R、T 数据，其中 metrics.csv 的增减列相对 K。记录求解警告与失败次数，不要根据结果改参数或重跑。

未完成也要记录实际状态及失败步骤。不上传个人信息或凭证，单独上传 T 的结果。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-T | 完成 | tmp-censor-T-results/censor_T | 1248 回合配对通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-T-results bash risk_mvp/share.sh "$T"
```

</details>


### censor-S（已完成）

结果在 `tmp-censor-S-results/censor_S`。RTX 5090 上五个成员各完成 3000 步。留出集损伤中位数和 20% 分位的平均倍数误差为 1.356、1.462，未执行抓取。

<details><summary>S 历史任务，不要执行</summary>

只验证增加材质和结构信息能否改善预测。沿用 O 的 52 张三视图、已知物体名称和重量。Astra 只补充主要接触材质、薄壁、内部空腔、填充物、硬芯或骨架、多孔属性。允许未知，不问损伤形式、不重评五级和置信度。沿用 P 的网格尺寸和质量、K 的 6293 条有效记录和相同训练设置。只在训练物体中选择有变化的属性列。保留原网络主体、损失和 5 个种子，输入层增加对应列。

**只在 RTX 5090 上训练，不能用 CPU 或其他设备代替。** 不重渲染、不采集新数据、不跑抓取、不改变控制余量。本轮只看首次抓取前的预测，不根据测试结果调参或重问。

#### 1. 同步和检查

在 5090 原仓库同一个 bash 会话执行。确认没有其他任务占用 GPU，保留原数据。拉取冲突、设备不符、测试未通过、资产校验失败就停止对应步骤，记下错误，不自行改程序。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
S=outputs/risk_mvp/censor_S
mkdir -p "$S"
git rev-parse HEAD | tee -a "$S/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

按实际编号指定唯一一张 RTX 5090，以下以 0 为例。

```bash
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" -m pytest -q risk_mvp/tests/test_censor_{p,s}.py | tee "$S/tests.log"
```

#### 2. 获取属性并重训

```bash
"$PY" -u -m risk_mvp.frontend.censor_s ask 2>&1 | tee -a "$S/ask.log"
```

模型预检失败不换模型。每件只问一次，中断后原命令续问，自动跳过成功的回答。检查 attributes.csv 共 52 件，报告未知项和明显识别问题，不手工改标签。成功后继续训练。

```bash
"$PY" -u -m risk_mvp.frontend.censor_s train 2>&1 | tee "$S/train.log"
```

检查 settings.json 的 GPU、6293 个样本、5 个成员各 3000 步，以及 translator.pt、translator.json、belief.json 和 encoding.json。模型权重留在 5090。只重建汇总时用 `"$PY" -m risk_mvp.frontend.censor_s report`。

#### 3. 汇报和上传

对比 P 和 S 的训练集、留出集、全部物体的预测中位数与 20% 分位误差，越接近 1 越好。报告 19 件留出物体中有多少改善、多少变差。结合 attributes.csv 和 comparison.csv 单列玉米、小食品盒、梨、茄子、纸杯蛋糕、彩椒、塑料碗与退化最大的物体。表中 cap 按 P 原始定义取 20% 分位并限制在 25 N，本轮不施力、不报告抓取成功率。

按实际情况修改以下状态和说明。失败也要记录，上传前检查日志不含个人信息和凭证，不上传 censor_S_private。只替换 S 专用结果目录。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-S | 完成 | tmp-censor-S-results/censor_S | 完成材质与结构判断及五级先验重训" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-S-results bash risk_mvp/share.sh "$S"
```

</details>


### censor-R（已完成）

结果在 `tmp-censor-R-results/censor_R`。给五级预测上限预留 10% 余量后，留出集无损拿住 252/456，压坏 14/456。全部无损拿住 729/1248，压坏 52/1248。

<details><summary>R 历史任务，不要执行</summary>

只给 Q 的五级预测上限留出 10% 控制余量。每指目标力上限取 min(25 N, 0.9 × P 预测损伤阈值的 20% 分位)。先乘 0.9，再应用电机上限。实际判损阈值、风险惩罚、O02、P 的预测分布、K 的防滑系数和原有手型分力比例都不变。不要用真实阈值定力，不开滑移收紧，不加材质或结构，不问 Astra，不重训。只新跑 R，复用 K、Q 两组归档。

**只在 RTX 5090 上运行。** 留出物体 19 件（种子 6300，456 次）先跑，训练物体 33 件（种子 5300，792 次）后跑。每件 24 个摆放，共 1,248 次。软体按刚体仿真，持续力判损。

#### 1. 同步和检查

在 5090 原仓库同一个 bash 会话执行。先确认 GPU 空闲。保留旧网格、输出和本机已有修改。同步冲突、设备不符、测试失败、缺资产或哈希不符时停止依赖步骤，按第 3 步记录，不改代码或换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
R=outputs/risk_mvp/censor_R
mkdir -p "$R"
git rev-parse HEAD | tee -a "$R/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

按实际编号指定唯一一张 RTX 5090，下面以 0 为例。

```bash
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" -m pytest -q risk_mvp/tests/test_censor_q.py risk_mvp/tests/test_censor_r.py | tee "$R/tests.log"
```

#### 2. 运行

```bash
"$PY" -u -m risk_mvp.frontend.censor_r run 2>&1 | tee -a "$R/terminal.log"
```

日志在 `$R/eval/O02_need_alloc_d52_{test,train}/run.log`。每批逐回合核对 K 的摆放、摩擦、质量、抓姿、判损阈值、防滑需求和预留 10% 后的上限。配对通过才写 done.txt。临时中断后同一命令续跑，跳过已完成批次；不根据成绩重跑。出错保留日志，不调参，不报不完整的总成绩。仅重做汇总可用 `"$PY" -m risk_mvp.frontend.censor_r report`。

#### 3. 汇报和上传

以 Q 为主要对照。summary.txt 末尾是 R 相对 Q 的增减，表内新增和减少列则以 K 为准。按留出、训练和全部报告首次无损拿住、压坏、掉落、未抓到和中止。对照 metrics.csv 和 pairs.csv 分析：

- Q_new_breaks：留出集 Q 相比 K 新增的 18 次压坏，有多少转为拿住、掉落、没抓到或仍然压坏。
- Q_new_holds：留出集 Q 相比 K 新增的 28 次拿住，R 保留了多少次。
- 单列纸杯蛋糕、茄子、梨、彩椒、玉米和小食品盒的变化。检查 R 自身是否出现新损伤。

按实际情况修改下面状态和说明。失败也记录。确认日志不含个人信息或凭证，独立上传 R 的结果。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-R | 完成 | tmp-censor-R-results/censor_R | 1248 回合配对通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-R-results bash risk_mvp/share.sh "$R"
```

</details>


### censor-Q（已完成）

结果在 `tmp-censor-Q-results/censor_Q`。留出集无损拿住 248/456、压坏 24/456，全部无损拿住 728/1248、压坏 61/1248。

<details><summary>Q 历史任务，不要执行</summary>

检验 P 的五级损伤先验能否提高首次无损抓取率。只跑 Q。基线直接用 K 的 O02_need_alloc，Q 只将 K 的 props/translator.json 换成 P 的 translator.json。保留 K 的 need.json、分力器、20% 分位上限、原网格和判损参数。沿用 K 运行时的 52 件清单，包括新版草莓和当时的网球阈值。修复后的图片仅用于生成 O 的等级，不替换抓取几何。不调用 Astra、不训练、不用真实阈值定力、不启用滑移收紧、不重试。

**只在 RTX 5090 上运行。** 留出物体 19 件（种子 6300，456 次）先跑，训练物体 33 件（种子 5300，792 次）后跑。每件 24 个摆放，共 1,248 次。软体按刚体仿真，持续力判损。结果体现整套新输入的影响，不能单独归因于等级数量。

#### 1. 同步和检查

在 5090 原仓库同一个 bash 会话执行。先确认 GPU 空闲。保留旧网格、输出和本机已有修改。同步冲突、设备不符、测试失败、缺资产或哈希不符时停止依赖步骤，按第 3 步记录，不改代码或换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
Q=outputs/risk_mvp/censor_Q
mkdir -p "$Q"
git rev-parse HEAD | tee -a "$Q/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

按实际编号指定唯一一张 RTX 5090，下面以 0 为例。

```bash
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" -m pytest -q risk_mvp/tests/test_censor_q.py | tee "$Q/tests.log"
```

#### 2. 运行

```bash
"$PY" -u -m risk_mvp.frontend.censor_q run 2>&1 | tee -a "$Q/terminal.log"
```

日志在 `$Q/eval/O02_need_alloc_d52_{test,train}/run.log`。每批逐回合核对 K 的摆放、摩擦、质量、抓姿、判损阈值、防滑需求和 P 的预测上限。配对通过才写 done.txt。临时中断后同一命令续跑，跳过已完成批次；不根据成绩重跑。出错保留日志，不调参，不报不完整的总成绩。仅重做汇总可用 `"$PY" -m risk_mvp.frontend.censor_q report`。

#### 3. 汇报和上传

对照 summary.txt、metrics.csv、pairs.csv，分别报告留出、训练、全部的无损拿住、压坏、掉落、未抓到和中止。说明新增拿住与原成功转失败、增加和避免压坏的次数。检查 K 留出集中 90 次需求力超过上限且提起或保持时失触的结果。单列玉米、小食品盒、茄子、梨、塑料碗、漱口水瓶及退化最多的物体。

按实际情况修改下面状态和说明。失败也记录。确认日志不含个人信息或凭证，独立上传 Q 的结果。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-Q | 完成 | tmp-censor-Q-results/censor_Q | 1248 回合配对通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-Q-results bash risk_mvp/share.sh "$Q"
```

</details>


### censor-P（已完成）

结果在 `tmp-censor-P-results/censor_P`。RTX 5090 上五个成员各完成 3000 步。留出集 20% 分位平均倍数误差从 2.005 降到 1.667，未跑抓取。

<details><summary>P 历史任务，不要执行</summary>

**只能在 RTX 5090 上训练。禁止在 Mac 或其他设备上训练，不允许 CPU 回退。** 本次只重训 ForceBelief 的损伤先验，检查 52 件物体的首次预测。O02、网络主体、训练步数、五个成员及采样方式不变。沿用 K 的真实网格尺寸和质量，将原三级输入替换成 O 的五级与置信度。不要调用 Astra，不重采数据，不改防滑下限，不跑抓取。

用 K 已归档的 33 件训练物体、8 档力、每件每档 24 次，共 6336 条记录，其中 6293 条提供有效删失观测。先验仅用实际施力及损伤记录拟合。19 件留出物体不参与拟合。设备检查不通过、网格或质量不符、测试失败则停止并记录，不自行改程序或换设备。

#### 1. 同步和检查

在原 5090 仓库同一 bash 会话执行，保留 K 的本机网格及新版草莓。先确认 5090 空闲。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
P=outputs/risk_mvp/censor_P
mkdir -p "$P"
git rev-parse HEAD | tee "$P/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

根据实际设备编号设置 CUDA_VISIBLE_DEVICES，让进程只看见一张 RTX 5090。以下例子为编号 0。

```bash
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" -m pytest -q risk_mvp/tests/test_censor_p.py | tee "$P/tests.log"
```

#### 2. 从头训练一次

```bash
"$PY" -u -m risk_mvp.frontend.censor_p train 2>&1 | tee "$P/train.log"
```

检查 settings.json 的 GPU 名称、6293 个有效样本和日志中五个成员各完成 3000 步。保存 translator.pt 在 5090 本机。只需重新生成比较表时运行 `"$PY" -m risk_mvp.frontend.censor_p report`。不要重新训练或根据留出集改参数。

#### 3. 汇报和上传

对比 K 与 P 的预测中位数、20% 分位和 25 N 限幅后的上限，分别报 33、19、52 件。误差倍数越接近 1 越好。列出玉米、小食品盒、梨、灯泡、塑料碗、草莓和薯片的变化。仿真参考值取 K 当时的区间，训练不读它作为标签。没有新的抓取成功率。记录、上传前检查日志不含个人信息，按实际状态改写下方说明，出错也上传已有日志。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-P | 完成 | tmp-censor-P-results/censor_P | RTX 5090 完成五级先验训练与 52 件预测对比" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-P-results bash risk_mvp/share.sh "$P"
```

</details>


### censor-O（已完成）

结果在 `tmp-censor-O-results/censor_O`。52 件五级易损程度分布为 3、19、14、7、9 件，原普通 33 件分为 0、14、14、5、0 件。只更新了视觉判断。

<details><summary>O 历史任务，不要执行</summary>

只对 52 件物体重新渲染、重新询问 Astra。每件用一张图，左到右为正视、侧视、俯视。提供已知名称和清单重量，不给尺寸、阈值、旧回答或训练测试身份。只输出整件物体的易损等级（1 非常易碎，2 易碎，3 普通，4 较为坚固，5 非常坚固）和置信度。单片薯片、空蛋糕纸托是 1 级示例。仅用训练物体作示例，不强制改答案。

本次同时改变了视图、文字输入和分级，不单独归因于等级数量。不训练 ForceBelief、不跑抓取、不覆盖任何原数据和旧模型。注意是字母 O。

#### 1. 同步、测试、渲染

使用原 5090 仓库和同一个 bash 会话。只读复用 censor-N 的七件修复副本、K 的新版草莓及另外 44 件 YCB 目录中的原网格。保留 outputs/risk_mvp/censor_N/assets 与 censor_K/assets。遇到冲突、缺文件、哈希不符或测试失败就记录并停止后续步骤，不要改代码或拿旧图代替。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
O=outputs/risk_mvp/censor_O
mkdir -p "$O"
git rev-parse HEAD | tee -a "$O/revision.txt"
"$PY" -m pytest -q -rs risk_mvp/tests/{test_censor_o,test_censor_n,test_censor_c,test_dataset52}.py 2>&1 | tee "$O/tests.log"
```

测试通过后执行。已有完整 render.json 且只是续问时，不要重新渲染。

```bash
"$PY" -u -m risk_mvp.frontend.censor_o render 2>&1 | tee "$O/render.log"
```

执行者打开 check_1.png 至 check_4.png 逐件检查 52 张三视图。确认无空白、异常裁切和灰色占位贴图，尤其检查小食品盒包装、红杯、两件罐头、餐盒、碗、实心果冻和新版草莓。单片薯片与空蛋糕纸托未使用支架或桌面。发现问题中止并记录，通过后直接继续。

#### 2. 52 件全部重新判断

```bash
"$PY" -u -m risk_mvp.frontend.censor_o ask 2>&1 | tee -a "$O/ask.log"
```

沿用项目默认模型、推理强度和预检。每件一次，不因判断与预期不同重问。中断恢复使用同一 ask 命令，已解析回答自动复用，输入有变动会停止。不要删除答案或上传同级目录 censor_O_private 中的调用日志。

#### 3. 汇报和上传

检查 grades5.json 和 comparison.csv 各 52 件。分别汇报 33 件训练、19 件留出、全部的等级分布，列出 N 中原为 normal 的物体现在各有多少落在五档，并单列玉米、小食品盒、大果冻、草莓、单片薯片和空蛋糕纸托。等级变化不能直接当作抓取成绩。五级结果先单独保存，不传给旧三级训练入口。

按实际结果修改状态和说明。失败也记录出错步骤，保留已有结果。上传前检查日志不含个人信息或凭证。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-O | 完成 | tmp-censor-O-results/censor_O | 52 件三视图和五级判断完成" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-O-results bash risk_mvp/share.sh "$O"
```

</details>


### censor-N（已完成）

结果在 `tmp-censor-N-results/censor_N_review`。七件修复后重新判断，小食品盒识别为印刷纸盒，置信度 0.46 → 0.96，等级仍为普通。只有大果冻从普通变为易碎。

<details><summary>N 历史任务，不要执行</summary>

只修复以下 7 件的视觉输入，重新渲染，检查后用原来的 VLM 各判断一次。**不重跑抓取，不重新训练，不改抓取用的 OBJ、碰撞、质量或损伤参数。** 使用原机器已准备好的 52 件资产，保留 K/L/M。程序在 `risk_mvp/frontend/censor_n.py`，仅向独立输出目录写入。

| 物体 | 检查重点 |
|---|---|
| 番茄汤罐头、金枪鱼罐头 | 能看见红白、蓝色包装及罐身纹理 |
| 小食品盒 | 能看见红白包装，不能仍是灰色软块 |
| 马克杯 ds_new_23 | 红色杯身和杯柄，勿混淆 ph_mug |
| 塑料碗 | 按 XML 的青绿色材质 |
| 薄塑料餐盒 | 进度页的浅青色展示色，保留盒盖和棱纹 |
| 大果冻 | 用 jelly_solid_v3/solid_surface.obj 替换空壳视觉模型，沿用黄色展示色。顶部封闭，无贯穿孔。仅影响视觉判断 |

#### 1. 同步、测试及渲染

在 5090 原仓库同一 bash 会话执行。不要覆盖原有改动，不并行启动其他实验。拉取失败、测试失败、哈希不符或缺文件时停下，按第 3 步记录。需要原机的 K 版 ycb 网格、dataset_44_snapshot_v1 的 PRL XML 和 PNG、实心果冻网格。缺失时报告具体路径，不替换为灰色图、不改代码。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
N=outputs/risk_mvp/censor_N
mkdir -p "$N"
git rev-parse HEAD | tee -a "$N/revision.txt"
"$PY" -m pytest -q -rs risk_mvp/tests/{test_censor_n,test_censor_c,test_dataset52,test_censor_k,test_frontend}.py 2>&1 | tee "$N/tests.log"
```

测试通过后再执行：

```bash
"$PY" -u -m risk_mvp.frontend.censor_n render 2>&1 | tee "$N/render.log"
```

核对 assets.json 和 render.json 各 7 项。**执行任务的 agent 打开 comparison.png 逐行看**，左边为原始输入、右边为修复后输入。检查上表七项，以及 UV 贴图是否错位、四视图是否完整、有无异常裁切或悬空。颜色检测不能代替检查果冻封口和包装贴图。任一项不合格就停在这里，保留图片并报告，不送入 VLM。全部合格直接继续。

#### 2. 只对 7 张新图重新判断

```bash
"$PY" -u -m risk_mvp.frontend.censor_n ask 2>&1 | tee "$N/ask.log"
```

沿用 censor ask 的默认模型、推理强度、提示词和等级。模型只看新四视图及尺寸，不提供正确答案、旧判断和对照图。预检不通过就停下，不换模型。临时中断后原命令续跑，成功解析的答案按图像和提示词缓存，不能因答案不理想重问。不要删除缓存，不上传 censor_N_private 下的调用日志。

#### 3. 汇报和上传

- 对照 comparison.csv 逐件报告物体名、材质、易碎等级和置信度的前后变化。grades_7.json 应恰好 7 件，grades.json 应有 52 件，另外 45 件与 K 相同。原回答不覆盖。尚未重训，不能用等级变化推断实际抓取成绩。
- 只上传七张四视图、对照图、结果表及检查记录。原始贴图、生成的视觉模型和调用日志留本机。以下命令同样适用于中断，按实际情况改状态及说明。上传前检查无个人信息或凭证。

```bash
R=outputs/risk_mvp/censor_N_review
mkdir -p "$R"
for f in revision.txt assets.json render.json comparison.png comparison.csv grades_7.json grades.json model.json tests.log; do
  if [ -f "$N/$f" ]; then cp "$N/$f" "$R/"; fi
done
if [ -d "$N/photos" ]; then cp -R "$N/photos" "$R/"; fi
echo "$(date -u '+%F %H:%M') | 5090 | censor-N | 完成 | tmp-censor-N-results/censor_N_review | 7 件视觉复核和 VLM 判断完成" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-N-results bash risk_mvp/share.sh "$R"
```

</details>


### censor-M（已完成）

结果在 `tmp-censor-M-results/censor_M`。真实阈值的 90% 作为目标力上限，1,248 回合配对通过。留出无损拿住 279/456、压坏 3/456，全部无损拿住 787/1248、压坏 40/1248。仅作诊断。

<details><summary>M 历史任务，不要执行</summary>

只跑仿真。检验给力控留出 10% 余量后，能否减少 L 的压坏，同时保留已挽回的抓取。真值只用于仿真诊断，不用于真机。**只补跑 M，K、L 用仓库归档。** 不重训，不调参，不开滑移收紧，不启动其他任务。

| 组别 | 每指目标力上限 | 来源 |
|---|---|---|
| K | ForceBelief 预测的 20% 分位，最高 25 N | tmp-censor-K-results/censor_K |
| L | min(真实损伤阈值, 25 N) | tmp-censor-L-results/censor_L |
| M | min(0.9 × 真实损伤阈值, 25 N) | 本轮新跑 |

只在目标力上限上乘 0.9，先乘后取电机上限。**物体判损仍用原始阈值**。合拢、预加载和分力器统一应用这个上限，保留 O02、原防滑需求估计、风险惩罚和 SOCP。用 K 的资产清单、网格和新草莓，软体按刚体仿真，只抓一次。每件 24 个摆放。先跑 19 件留出物体（种子 6300，456 次），再跑 33 件训练物体（种子 5300，792 次），合计 1,248 次。

#### 1. 同步和检查

用原 5090 仓库和已有网格，在同一 bash 会话执行。先确认没有其他任务占用 GPU。拉取冲突、缺资产、版本不符、测试失败或配对失败时，保留日志，按第 3 步记录，不自行改代码或重做资产。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
M=outputs/risk_mvp/censor_M
mkdir -p "$M"
git rev-parse HEAD | tee -a "$M/revision.txt"
"$PY" -m pytest -q -rs risk_mvp/tests/{test_censor_m,test_censor_l,test_censor_k,test_need_force,test_dataset52,test_censor_c,test_frontend}.py 2>&1 | tee "$M/tests.log"
```

#### 2. 运行

```bash
"$PY" -u -m risk_mvp.frontend.censor_m run 2>&1 | tee -a "$M/terminal.log"
```

两个批次串行。脚本先校验 K、L 的输入和结果，再核对 M 与 K 的摆放、抓姿、质量、摩擦、判损阈值、重试次数和目标上限。日志在 `$M/eval/oracle_d52_{test,train}/run.log`，结果中的 cap_fraction 为 0.9。通过校验后写 done.txt。中断或临时故障恢复后原命令续跑，不删除完成标记。不得因成绩差重跑。未跑齐不报总成绩。仅重建汇总用 `"$PY" -m risk_mvp.frontend.censor_m report`。

#### 3. 汇报和上传

- 按训练、留出、全部分别报告 K/L/M 首次无损拿住、压坏、掉落、没抓到和中止。summary.txt 末尾单列 M 相对 L 的变化，表内的新增与减少均相对 K。
- metrics.csv 的 L_new_breaks 是 L 相对 K 新增的 77 次压坏（训练 40，留出 37）。列出 M 挽回、仍压坏、转掉落和没抓到的次数。另报 K 留出集中原有的 90 次 late_over_cap 和 28 次 late_with_room。
- pairs.csv 每个摆放一行。检查玉米、小食品盒、梨、茄子、饼干纸盒，并说明哪些物体原本拿住、降低上限后掉落。区分控制目标与实际持续力，发生损伤时峰值统计含判坏当步。
- 追加实际状态，按结果修改下面的状态和说明，再上传。只替换 M 专用结果目录。检查日志不含个人信息或凭证。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-M | 完成 | tmp-censor-M-results/censor_M | 全部步骤通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-M-results bash risk_mvp/share.sh "$M"
```

</details>


### censor-L（已完成）

结果在 `tmp-censor-L-results/censor_L`。1,248 次配对通过。留出集无损拿住 238 → 251，压坏 10 → 47。全部无损拿住 735 → 737，压坏 60 → 136，新增压坏 77 次，避免 1 次。

<details><summary>L 历史任务，不要执行</summary>

**只做仿真，禁止用于真机。** 这次要回答：K 中提起或保持时失去接触，有多少次能靠改变指尖力上限挽回，又有多少次会压坏？不重训、不调参、不调用大模型、不开滑移收紧。不启动其他任务。

| 组别 | 每根施力手指的目标力上限 | 执行 |
|---|---|---|
| K | ForceBelief 的 20% 分位，最高 25 N | 复用 `tmp-censor-K-results/censor_K/eval/O02_need_alloc_d52_*`，不重跑 |
| oracle | 当前摆放的仿真损伤阈值与 25 N 中的较小值 | 新跑 |

两组均用冻结的 O02、K 的易碎度预测和两指/三指防滑系数、同一个 SOCP 分力器和原风险惩罚。只改变硬上限，起始力和分力下限仍按原规则截到该上限。硬上限约束控制器的目标力，实际接触力可能超调。两组都用持续力判损，软体按刚体仿真，首次失败就结束，不允许重试。oracle 的真值仅用于仿真对照，不能解释为可部署的成功率上界。

沿用 K 的 52 件清单，包含新版草莓 21.75 g。网球参数后来改过，脚本从 K 的提交恢复当时的 manifest 到 L 的输出目录，不改工作树和 K 的记录。训练物体 33 件种子 5300，留出物体 19 件种子 6300，每件 24 个相同摆放，每组 1,248 回合。仅补跑 oracle 两个批次共 1,248 回合，先留出、后训练。核对 K 的代码、参数、OBJ、摆放、抓姿和损伤阈值。

#### 1. 同步和测试

在 5090 原仓库用同一个 bash 会话执行。保留 K 的本机网格，不重做资产。确认没有同任务或占用 GPU 的其他仿真。同步冲突、缺资产、参数版本不符或测试失败，停下并按第 3 步记录，禁止自行改代码、跳过校验或重采样。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
L=outputs/risk_mvp/censor_L
mkdir -p "$L"
git rev-parse HEAD | tee -a "$L/revision.txt"
"$PY" -m pytest -q -rs risk_mvp/tests/{test_censor_l,test_censor_k,test_need_force,test_dataset52,test_censor_c,test_frontend}.py 2>&1 | tee "$L/tests.log"
```

#### 2. 运行

```bash
"$PY" -u -m risk_mvp.frontend.censor_l run 2>&1 | tee -a "$L/terminal.log"
```

按批次串行。日志在 `$L/eval/oracle_d52_{test,train}/run.log`。通过逐回合配对检查才写 done.txt。某批次失败时脚本仍会尝试另一批次。临时故障恢复后原命令续跑，保留已成功的组。不要删除完成标记，不因成绩重跑。校验失败或仍有错误就上传现有结果和日志，不报告不完整的总成绩。只重新汇总用 `"$PY" -m risk_mvp.frontend.censor_l report`。

#### 3. 汇报和上传

- `summary.txt` 分训练、留出、全部，报告两组首次无损拿住、压坏、掉落、未抓到和中止。对照 K，同时报原失败转成功、原成功转失败和新增压坏次数。
- `metrics.csv` 有每个物体和按 **K 原结果** 固定的子集。留出物体的 late_over_cap 是 K 提起或保持时失去接触且需求超过预测上限的 90 次，late_with_room 是其余 28 次。分别报挽回、仍掉落、转为压坏的次数。
- `pairs.csv` 一行对应一个摆放。检查小食品盒、玉米、梨、茄子、饼干纸盒，并列出损伤增加最多的物体。区分指令上限和实际峰值持续力。只报告观察到的变化，不改策略。
- 在 STATUS.md 末尾追加实际状态和一句话结果。按实际情况修改以下示例。使用独立目录，保留 K 和其他实验。检查日志不含个人信息和凭证。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-L | 完成 | tmp-censor-L-results/censor_L | 全部步骤通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-L-results bash risk_mvp/share.sh "$L"
```

</details>


### censor-K（已完成）

结果在 `tmp-censor-K-results/censor_K`。O02_need_alloc 留出 238/456 次无损拿住、10 次压坏、154 次掉落、54 次未抓到。首次抓取，软体按刚体仿真。下列命令仅供追溯。

<details><summary>K 历史任务，不要执行</summary>

只执行本节。用已冻结的 O02 重新采集训练数据，重训 ForceBelief 的损伤先验、拟合防滑力下限，再评价 52 件物体。**不训练抓姿、不换默认 policy.py、不启动 pose-select-B**。如已有其他任务占用 GPU，等它结束，不中断。代码入口 `risk_mvp/frontend/censor_k.py`。

- O02 为 `risk_mvp/frontend/policies/agent_O02.py`，MD5 为 `ec338727354a09e40a5ef002ef56bfc0`。D20 取 `tmp-grasp-results/dataset52_B/policy_agent.py.txt`，MD5 为 `32bfb1e4f1a81ac7157cd16f87e2cba3`。
- 使用 dataset_release/52。新版草莓（21.75 g，40 × 32 × 33 mm）从 GLB 转成 K 独立的 OBJ，渲染、尺寸、训练和评价均走这个网格。其余 51 件复用本机准备好的 OBJ 和 J 的易碎等级。只给新版草莓渲染一次、调用一次原有 `censor ask`。沿用默认模型和推理强度，预检失败就记录并停下，不换模型、不因答案重问。
- 所有物体按刚体仿真，按持续指尖力判损。采集和评价都只尝试一次。33 件训练物体，种子 2，每件 24 个摆放，拇指 0.25、0.5、1、2、4、8、16、32 N，共 6,336 回合。同一摆放在各档使用相同的隐藏阈值。训练用实际施力和损伤结果，`--prior outcomes`，不用真值阈值作标签。按 J 的配置从头训练 5 个成员、各 3000 步，按训练物体留一法拟合两指和三指下限系数。检查点留在本机。
- 冻结后四组用相同的新摆放，33 件用种子 5300，19 件用 6300，每件 24 次，每组 1,248 回合，共 4,992 回合。禁用重试，不根据评价结果调整任何方法。训练用的易碎等级、质量、尺寸来自物体信息，19 件留出物体的抓取结果不参与拟合。

| 方法 | 选姿 | 定力 |
|---|---|---|
| D20_need_alloc | D20 | 与 O02_need_alloc 共用 K 的先验、下限系数和分力器，只换抓姿 |
| O02_fixed2 | O02 | 固定拇指 2 N，其他手指按手型比例 |
| O02_alloc_q10 | O02 | 损伤分布的 10% 分位作下限，20% 分位作上限 |
| O02_need_alloc | O02 | 用拟合的防滑力作下限，超过 20% 分位则截到该上限 |

#### 1. 在 5090 原仓库同步、检查

在同一 bash 会话运行。保留本机资产和已有改动。拉取冲突、版本不符、缺资产或测试失败，停止依赖步骤并按第 3 步记录。不要自行改代码或覆盖历史结果。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
K=outputs/risk_mvp/censor_K
mkdir -p "$K"
git rev-parse HEAD | tee -a "$K/revision.txt"
"$PY" -m pytest -q -rs risk_mvp/tests/{test_censor_k,test_need_force,test_dataset52,test_censor_c,test_frontend,test_pose_select_b,test_pose_select}.py 2>&1 | tee "$K/tests.log"
```

#### 2. 启动，按组串行执行

```bash
"$PY" -u -m risk_mvp.frontend.censor_k run 2>&1 | tee -a "$K/terminal.log"
```

按等级、八档采集、拟合、八组评价执行。只在留出评价子进程设置 FRONTEND_HOLDOUT。查看 `$K/logs/` 中各阶段的 log 和 done.txt。某组出错继续其他独立组，数据不全不训练，训练失败不评价，结果不全不出总表。中断或临时故障恢复后用原命令续跑，已完成组自动跳过。不要手动删除完成标记，不要并发跑同一目录，不要因分数低重跑。代码、资产或冻结参数变化时禁止混用结果。只能用 `"$PY" -m risk_mvp.frontend.censor_k report` 单独重建已有结果的汇总。

#### 3. 记录、上传

完成后检查 `$K/summary.txt`、`$K/metrics.csv`、`$K/need.json` 和 `$K/translator/translator.pt`。按训练物体、留出物体、全部分别报四组首次无损拿住、压坏、掉落、没抓到、中止和超过上限的次数。给出两指和三指系数、O02_need_alloc 相对另外三组的差异和主要退化物体，单列薯片、草莓、纸托和小面包。未完成就报告出错阶段和已有结果。

按实际状态修改下面的“完成”和说明后执行。独立目录保留 J、抓取线和其他历史结果。上传前检查日志不含个人信息和凭证。仅上传结果和日志，模型文件留在 5090。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-K | 完成 | tmp-censor-K-results/censor_K | 全部步骤通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-K-results bash risk_mvp/share.sh "$K"
```

</details>


### 2026-12-23-censor-J（已完成）

结果在 `tmp-censor-results/censor_J`。D20 测试 456 回合，need_alloc 和 alloc_q10 分别拿住 220、198 次，压坏 9、12 次，拿住率提升 4.82 个百分点，未过原目标。旧评价允许重试。K 使用新草莓、O02 和新摆放，D20 也重新评价。

<details><summary>J 历史命令，不要执行</summary>



- 发布者：Claude 会话（ForceBelief 线）
- 执行者：5090 上的 agent（用户已同意）

`dataset-52-B` 的结果已核对，抓取程序定稿为 `outputs/risk_mvp/dataset52_B/policy_agent.py`（md5 `32bfb1e4f1a81ac7157cd16f87e2cba3`）。估计 3–4 小时机时，另问大模型 52 次易碎等级。不改抓取程序。

比较四种定力方式，抓取程序、信念、摆放都一样，判压坏：
1. `fixed_q10`：固定力 = 压坏信念的 10% 分位。
2. `alloc_q10`：现在的分力器，下限 10% 分位，上限 20% 分位。
3. `need_fixed`：固定力 = 至少要的力，不超过 20% 分位，不用分力器。
4. `need_alloc`：分力器，下限换成至少要的力，上限不变。**要检验的是它。**

"至少要多大力"的系数只从 33 件训练物体的滑落结果来。**先定好系数再跑测试物体，看到测试成绩后不改。** 通过标准（事先定好）：19 件测试物体上，`need_alloc` 的拿住率比 `alloc_q10` 高 5 个百分点以上，压坏率最多高 1 个百分点。

规则：
1. 按顺序执行。某一步失败时不要改代码：记下来，能继续的步骤继续做，最后照常上传。
2. md5 不一致、测试没有全部通过、照片不是 52 张，或 8 档数据补跑后仍不齐，就停下，上传日志。
3. 问等级只能通过 `censor ask`，用它默认的模型和推理强度；模型检查不通过就停下问用户。锚点答案不一致时只记录，不重问。
4. 不看测试成绩去改系数、信念或程序。每种方式只评测一次；只有程序报错的那一路可以用原命令重跑。
5. **薯片检查**：第 2 步先跑 0.25 N 和 0.5 N。`dataset-52-B` 里薯片从 19/24 掉到 2/24，开发记录显示主要是默认力从 0.3 N 变成 2 N 造成的（旧抓姿用 2 N 也只有 1/12），但新抓姿在小力下还没测过。0.25 N 时，薯片既没拿住也没碎的次数超过 12/24，说明新抓姿本身不行：停下，写给用户，不跑后面的步骤。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
unset FRONTEND_HOLD_K FRONTEND_HOLDOUT
L=outputs/risk_mvp/task_logs_censor; J=outputs/risk_mvp/censor_J; POL=outputs/risk_mvp/dataset52_B/policy_agent.py
D52=risk_mvp/frontend/dataset52.py; NF=risk_mvp/frontend/need_force.py; PY=.venv/bin/python
mkdir -p $L && rm -f $L/* && mkdir -p $J/data $J/eval
md5sum $POL | tee $L/0_inputs.txt          # 应为 32bfb1e4f1a81ac7157cd16f87e2cba3
$PY -m pytest -q risk_mvp/tests/test_need_force.py risk_mvp/tests/test_dataset52.py risk_mvp/tests/test_censor_c.py risk_mvp/tests/test_frontend.py 2>&1 | tail -n 5 | tee $L/0_tests.log   # 有失败就停

# 1. 照片和易碎等级（52 件）
IDS=$($PY -c "import json;d=json.load(open('docs/dataset_52_split.json'));print(*[e['id'] for e in d['train']+d['test']])")
$PY $D52 astra -- render --objects $IDS --out $J/astra > $L/1_render.log 2>&1; ls $J/astra/photos | wc -l      # 52
$PY $D52 censor ask --photos $J/astra/photos --out $J/astra 2>&1 | tee $L/1_ask.log

# 2. 8 档力，只用训练物体，两路并行
lev() { $PY $D52 censor run --level $1 -- run --policy $POL --split d52_train --seed 0 --damage --out $J/data/L$1 > $L/2_L$1.log 2>&1; }
lev 0.25 & lev 0.5 & wait
$PY -c "import json;r=[x['final'] for x in json.load(open('$J/data/L0.25/results.json'))['records'] if x['object']=='ph_crisps'];b=sum(x not in ('held','broke') for x in r);print('crisps 0.25 N: held',r.count('held'),'broke',r.count('broke'),'dropped',b,'of',len(r),'STOP' if b>12 else 'OK')" | tee $L/2_crisps_check.txt     # STOP 就停在这里上传
for p in "1 2" "4 8" "16 32"; do set -- $p; lev $1 & lev $2 & wait; done
ls $J/data/L*/results.json $J/data/L*/level.json | wc -l      # 16，少了就用原命令补跑那一档

# 3. 重训翻译器，定系数（只用训练物体）
$PY $D52 censor train --data $J/data --grades $J/astra/grades.json --out $J/translator 2>&1 | tee $L/3_train.log
$PY $D52 censor props --grades $J/astra/grades.json --belief $J/translator/belief.json --out $J/props 2>&1 | tee $L/3_props.log
$PY $NF fit --data $J/data --props $J/props/translator.json --out $J/need.json 2>&1 | tee $L/3_need.log

# 4. 四种方式，训练和测试各一次
T=$J/props/translator.json
one() { # 名字 划分
  local R="run --policy $POL --split $2 --damage --out $J/eval/$1_$2"
  case $1 in
    fixed_q10)  $PY $D52 censor run --belief $T -- $R ;;
    alloc_q10)  $PY $D52 censor run -- $R --hold moduleB_fb_q --astra $T ;;
    need_fixed) $PY $NF run --need $J/need.json --fixed $T -- $R ;;
    need_alloc) $PY $NF run --need $J/need.json -- $R --hold moduleB_fb_q --astra $T ;;
  esac > $L/4_$1_$2.log 2>&1
}
for m in fixed_q10 alloc_q10 need_fixed need_alloc; do one $m d52_train & FRONTEND_HOLDOUT=1 one $m d52_test & wait; done
for s in d52_train d52_test; do $PY $D52 table --runs $(for m in fixed_q10 alloc_q10 need_fixed need_alloc; do echo $m=$J/eval/${m}_$s; done) --out $J/table_$s 2>&1 | tee $L/5_table_$s.log; done
```

```bash
# 5. 上传（目录会整个替换，以前的结果一起传）
echo "$(date -u '+%F %H:%M') | 5090 | censor-J | 完成 | tmp-censor-results/censor_J | <一句话>" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-results bash risk_mvp/share.sh $J $(ls -d outputs/risk_mvp/censor_[D-H] 2>/dev/null) $L
```

写给用户：四种方式的拿住、压坏、掉落；`need.json` 的系数；多少次"至少要的力"超过了上限（`over_cap`）；是否达到通过标准。


</details>


### 2026-12-23-dataset-52-final（已完成）：按用户定的最终损伤区间重新生成 52 件清单

结果见 `STATUS.md`。

### 2026-12-21-tdg-B（已完成）：baseline TacDexGrasp，合拢用 PoseCoder 的力

结果在 `tmp-baseline-results/tdg_B/`。TacDexGrasp 训练拿住 16% / 压坏 32% / 掉落 52%，测试 0% / 3% / 97%（我们 69% / 6% / 25%，82% / 0% / 18%）。两种失败：重的物体（苹果、香蕉、猕猴桃、文具盒、漱口水、橘子）抬起后约 10 拍就掉——抬起时目标力从 2 N 降到初值（20 g、摩擦 0.4）算出的零点几牛，物体开始滑，测到的重量偏小（苹果约 2 N 只估出 0.4 N），力加不回来；轻的物体（纸托、薯片、饼干、咖啡盒）手指间的力没抵消，估的重量偏大（咖啡盒 0.63 N 估出 6.8 N），力加到 16–23 N 压坏。海绵 96% 拿住。论文没给的数值（两个权重、窗口长度）是我们一次定的，没有调。


### 2026-12-21-tdg-A（已完成）：baseline TacDexGrasp 第一次

结果在 `tmp-baseline-results/tdg_A/`。TacDexGrasp 训练拿住 11%、测试 1%（我们 69% / 82%）。**不算数**：合拢时碰到的手指只用 0.2 N 贴着，拇指被弹开（苹果 23/24 合拢就丢），物体抬不起来，估的重量一直很小（香蕉 1.3 N 只估出 0.1 N）。另外纸托（2 g）估出 1.5 N、力加到 23 N 全压坏，这是"各手指力相加估重量"本身的弱点。tdg-B 合拢改用 PoseCoder 的力重跑。我们的方法在 3 个软物体（按刚体）上：海绵 62%、小面包 100%、捏捏玩具 88%，没压坏。


### 2026-12-21-soft-B（已完成）：FEM 抓取诊断

结果在 `tmp-soft-results/soft_B/`。3 个软物体、拇指 0.5 / 1 / 2 / 4 N：原设置（摩擦 0.8）和仿真步长减半**全部掉落**；摩擦调到 2 后三个都在 2 N 和 4 N 拿住；力读数改用电机力矩，只有 4 N 拿住。整体形变 d 最大 1.76%，从没到 10%。局部压缩应变在 0.5 N 时就有 0.6–1.0，几乎不随力变化，不能用来判压坏。结论：FEM 里手和软物体之间的摩擦远小于设定值（4 g 的海绵按摩擦 0.8 算 0.03 N 就够），这一版 FEM 还不能用来比较力的大小。


### 2026-12-21-censor-H（已完成）：分力器上限试 20% / 30% / 50%

结果在 `tmp-censor-results/censor_H/`（20% 即 censor-G）。训练拿住 64% / 62% / 61%，压坏 7% / 9% / 11%；测试拿住 82% / 79% / 78%，都没压坏。上限越高，压坏越多，拿住没有变多（香蕉压坏 4% → 17% → 29%）。**上限定 20%**（`slip_reflex.Q_CAP` 默认值不变）。


### 2026-12-21-censor-G（已完成）：保留分力器，下限 = 信念 10% 分位 × 抓法比例，上限 = 20% 分位

结果在 `tmp-censor-results/censor_G/`。训练拿住 64% / 压坏 7% / 掉落 28%（censor-F 固定力 70% / 5% / 24%），测试 82% / 0% / 18%（固定力 81% / 0% / 19%）。分力器几乎一直停在下限：三指抓取的力和固定力一样（苹果 9.77 / 4.88 / 4.88 N），两指抓取（香蕉、饼干、猕猴桃）解不平扭矩，只多加了 0.1–0.6 N。苹果力完全相同，拿住却从 92% 掉到 71%，差别多半来自这组用了分段抬升（固定力那组是一次抬起），不是分力器。文具盒仍 0/24。


### 2026-12-21-censor-F（已完成）：不用分力器，拇指力定在信念 10% 分位；另一组加"滑过 2 mm 就 ×1.1"

结果在 `tmp-censor-results/censor_F/`，9 个刚体 + 3 个测试物体：

| 做法 | 训练 拿住 / 压坏 / 掉落 | 测试 拿住 / 压坏 / 掉落 |
|---|---|---|
| censor-D 分力器（5% 门槛） | 47% / 6% / 47% | 68% / 0% / 32% |
| censor-E 比值防滑 | 44% / 30% / 25% | 60% / 6% / 35% |
| **固定在 10% 分位** | **70% / 5% / 24%** | **81% / 0% / 19%** |
| 固定 + 滑 2 mm 收紧 | 63% / 10% / 26% | 72% / 7% / 21% |

固定力和离线估算（61–71%）对得上。收紧反而变差：苹果 92% → 62%（力大了被挤掉），橘子压坏 0 → 21%。文具盒两种都是 0%（两指扭矩问题没解决）。


### 2026-12-21-censor-E（已完成）

结果在 `tmp-censor-results/censor_E/`。新分力模式 `moduleB_fb_tac`（真机摩擦规则、不设 5% 门槛、每拍按实测切向力 ÷ 0.4 抬下限），9 个刚体：训练拿住 47% → 44%、压坏 6% → 30%、掉落 47% → 25%；测试拿住 68% → 60%、压坏 0 → 6%。比值信号分不开滑和不滑（拿住的抓取中位数也有 0.45），下限一直往上抬：纸托 2 g 抬到 4 N（压坏 79%），猕猴桃 20 N（压坏 67%）。文具盒抬到 17 N 仍掉 88%。


### 2026-12-20-soft-A（已完成）

结果在 `tmp-soft-results/soft_A/`。42 次 FEM 抓取，形变都没过 10%（8 N 时最大 2.2%，手指下局部陷 6–12 mm，被整体平均冲淡）。拿起来要的力和重量无关（4 g 海绵 4 N 掉、8 N 才拿住），像是 FEM 接触的问题。三种做法回放：等级查表 6/9 拿住，翻译器、Astra ×4 0/9。这版 FEM 结果先不用。

### 2026-12-20-censor-D（已完成）

结果在 `tmp-censor-results/censor_D/`。新阈值下翻译器：薯片 0.58 N，纸托 1.03 N，灯泡仍低约 5 倍。测试拿住：等级查表 18%，翻译器 68%，Astra ×4 68%；训练 64% / 51% / 49%。问题在分力器：用的 `moduleB_fb` 没开防滑（检测到滑移 72%，收紧 0 次）；两指捏仍解不出来（文具盒 100%、香蕉 94%、饼干 77%）。


### 2026-12-20-censor-C（已完成）

结果在 `tmp-censor-results/censor_C/`（提交 b454ac8）。Astra 等级：易碎有薯片、蛋糕纸托；结实有文具盒、海绵、捏捏玩具；其余都是普通。三个例子物体按给的回答。采数据 8 档力，共 2304 次抓取，压坏比例从 1%（0.25 N）到 56%（32 N），数据覆盖了阈值范围。

**翻译器给的中位数和数据集范围**：训练物体大多接近（苹果 21 N / 12–50，文具盒 45 N / 40–120，海绵 58 N / 30–90）。测试物体：橘子 16 N / 8–32 准；漱口水瓶 20 N / 15–60 偏低；灯泡 4.7 N / 10–60 低了约 5 倍。

| 做法 | 测试 拿住 | 压坏 | 掉落 | 训练 拿住 | 压坏 | 掉落 |
|---|---|---|---|---|---|---|
| 等级查表（0.5 / 2 / 8 N） | 18% | 0% | 82% | 66% | 2% | 32% |
| 翻译器 + 分力器 | 68% | 0% | 32% | 51% | 9% | 38% |
| Astra 数字 ×4 + 分力器 | 67% | 0% | 33% | 51% | 9% | 38% |

- **两种信念在抓取里分不出高下**：测试物体三种做法都没有压坏，差别全在拿不拿得住。
- **分力器本身的问题盖过了信念的差别**：
  1. 两指捏（香蕉、饼干、薯片、文具盒、海绵）时，分力器每一次都解不出来。香蕉的力被推到 7–25 N，压坏 21%；文具盒、饼干、海绵的力停在 0.3 N 下限，掉落 92–100%。
  2. 分力器接管之前，手指按程序默认力合拢：蛋糕纸托分力后只有 0.3 N，却压坏 62%（查表 0.5 N 时 0%）。
  3. 0.3 N 下限有时已经超过薯片的阈值。
- 等级查表在测试物体上 2 N 拿不住漱口水瓶（0%）和橘子（12%）。

### 2026-12-11-censor-A1（已完成）

结果在 `tmp-censor-results/`（`sheets/`、`vlm/labels.json`、`task_logs_censor/`）。运行在 commit 8d1e861 的独立 worktree 里。

- **模型**：命令没指定 `--model`，codex 用了本机默认的 gpt-6.1-terra（reasoning effort xhigh），不是 Astra；`vlm_labels.png` 标题里的 "Astra" 是脚本写死的。用户确认这批结果照样用。
- 出图检查全部通过（包围盒最大差 2.1 mm），32 个物体都正立、有纹理。96 次回答全部解析成功。梨（new_05）的 4 号区域四个方向都看不到，没有标签。
- 整体判断：普通 14、易碎 11、结实 7。区域标签大多是"普通"。
- 和我们的分类对不上、之后要留意的：纸筒判成木头、结实（5–15 N，渲染出来像木头）；小食品盒判成薄纸盒、易碎（我们归在坚固物体）；厨房海绵判成结实（5–10 N）、毛绒兔结实（2–8 N）；水果除番茄外都是"普通 2–4 N"。果冻、豆腐、解压球的模型是纯色几何体，外观信息很少。
- 力范围是模型看图给的先验，不是测出来的损伤阈值。

