# 5090 任务：ForceBelief 线（新物体）

> 本文件放 ForceBelief（CensorBayes + 分配器）在 48 个物体上的任务。老的风险模型线任务在 `tasks_5090/TASK_risk.md`（不改），抓取线在 `tasks_5090/TASK_grasp.md`。
> **2026-12-15 起仓库不再跟踪 `configs/v1/objaverse_assets/`**（13 个 Objaverse 模型，约 40 MB，提交 f3f3b69）。`git pull` 会把这些文件从工作目录删掉；任务里 pull 之后加一行（同 `TASK_grasp.md`），从上一个提交把它们取回本机（取回后仍不被跟踪）。软体抓取和面包、纸杯、玻璃杯、茶杯、灯泡、鹅蛋都要用它们。
> 编号带 `censor`。结果上传到 `tmp-censor-results/`（`DEST=tmp-censor-results bash risk_mvp/share.sh ...`），日志放 `outputs/risk_mvp/task_logs_censor`。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务

### 2026-12-21-censor-G：保留分力器，从"信念压坏概率 10%"的力起步，最多到 20%；另一组再加"滑过 2 mm 就收紧一点"

- 发布者：云端 Claude 会话（ForceBelief 线）
- 执行者：5090 上的 agent（或你本人）

#### 目的（约 20 分钟，不用编码 agent，不问 Astra，不重训）

censor-F 不用分力器、拇指力直接定在信念 10% 分位：9 个刚体训练拿住 70%、测试 81%（censor-D 47% / 68%）。用户决定**保留分力器**：分力器每根手指的力从同一个起点出发，在上限内补够平衡和摩擦，跑两种（新模式在 `slip_reflex.py`，提交见 STATUS）：

| 做法 | 力怎么定 |
|---|---|
| A `moduleB_fb_q` | 分力器（压坏当扣分、不设门槛，真机摩擦规则，每拍都解）。每根手指的**下限** = 翻译器信念的 10% 分位 × 抓法里这根手指的力占比；**上限** = 信念 20% 分位。分力器在这个范围里补够平衡和摩擦需要的力。 |
| B `moduleB_fb_q_slip` | A，再加：抬起和拿住时，手指接触点在手腕坐标里滑过 2 mm，所有下限 ×1.1，分力器马上重解；每再滑 2 mm 再加一次，不超过上限。 |

翻译器用 censor-D 的 `props/translator.json`。3 个软物体不跑（FEM 另一条线）。训练 9 个刚体 + 测试 3 个。

#### 规则

1. 先 `git pull`，严格按顺序执行，输出用 `tee` 写进 `outputs/risk_mvp/task_logs_censor`。某一步失败时**不要修改代码**：记下来，继续其他步骤，最后照常上传。
2. 不要设置 `FRONTEND_HOLD_K`。
3. 跑完按 `AGENTS.md` 在 `tasks_5090/STATUS.md` 末尾追加一行，再上传。

#### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
unset FRONTEND_HOLD_K
L=outputs/risk_mvp/task_logs_censor; D=outputs/risk_mvp/censor_D; X=outputs/risk_mvp/censor_E; F=outputs/risk_mvp/censor_F; G=outputs/risk_mvp/censor_G; POL=risk_mvp/frontend/policies/agent_AO.py
mkdir -p $L && rm -f $L/* && rm -rf $G && mkdir -p $G
ls $D/props/translator.json $D/eval/grade_table_train/results.json $X/tac_train/results.json $F/belief_train/results.json | tee $L/0_inputs.txt   # 四个都要在
md5sum $POL | tee -a $L/0_inputs.txt                                                                  # a976d4b7...
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py risk_mvp/tests/test_censor_c.py 2>&1 | tail -n 3 | tee $L/0_tests.log   # 79 passed

RIGID="ph_apple ph_banana ph_chip_tube ph_coffee_box ph_cookie ph_crisps ph_cupcake_box ph_kiwifruit ph_pencil_case"
CC="risk_mvp/frontend/censor_c.py run"
A="--damage --astra $D/props/translator.json"
FRONTEND_HOLDOUT=0 .venv/bin/python $CC -- run --policy $POL --split phone_train --objects $RIGID $A --hold moduleB_fb_q --out $G/q_train > $L/1_q_train.log 2>&1 &
FRONTEND_HOLDOUT=1 .venv/bin/python $CC -- run --policy $POL --split phone_test $A --hold moduleB_fb_q --out $G/q_test > $L/1_q_test.log 2>&1 &
FRONTEND_HOLDOUT=0 .venv/bin/python $CC -- run --policy $POL --split phone_train --objects $RIGID $A --hold moduleB_fb_q_slip --out $G/qslip_train > $L/1_qslip_train.log 2>&1 &
FRONTEND_HOLDOUT=1 .venv/bin/python $CC -- run --policy $POL --split phone_test $A --hold moduleB_fb_q_slip --out $G/qslip_test > $L/1_qslip_test.log 2>&1 &
wait
tail -n 2 $L/1_*.log
.venv/bin/python risk_mvp/frontend/phone15.py table --rigid-only --runs fb_test=$D/eval/translator_test belief_test=$F/belief_test slip_test=$F/slip_test q_test=$G/q_test qslip_test=$G/qslip_test fb_train=$D/eval/translator_train belief_train=$F/belief_train slip_train=$F/slip_train q_train=$G/q_train qslip_train=$G/qslip_train --out $G/table 2>&1 | tee $L/2_table.log
```

某一路报错（比如读 URDF 失败）就用原命令重跑那一路，再重新生成表。

#### 上传

censor-D、censor-F 的结果一起传，`tmp-censor-results/` 会整个替换：

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-G | 完成 | tmp-censor-results/censor_G | <一句话>" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-results bash risk_mvp/share.sh outputs/risk_mvp/censor_G outputs/risk_mvp/censor_F outputs/risk_mvp/censor_D outputs/risk_mvp/task_logs_censor
```

#### 我会看什么

1. A 和 censor-F 的固定力（训练 70%、测试 81%）比，分力器是帮忙还是拖后腿；还有多少回合解不出来（`force_module.first_infeasible`）。
2. B 比 A 多拿住多少、多压坏多少；收紧了几次（`slip_tightens`），滑了多远（`slip_max_mm`，A 也记）。
3. 文具盒（下限约 19 N，离线看 16 N 会被挤飞）和测试物体（灯泡、漱口水瓶、橘子）。

### 2026-12-21-soft-B：FEM 抓取诊断——为什么 4 g 的海绵要 8 N 才拿得起来（**censor-G 跑完再跑**）

- 发布者：云端 Claude 会话（FEM 线）
- 执行者：5090 上的 agent（或你本人）

#### 目的（约 50 分钟，GPU，不用编码 agent，不问 Astra）

FEM 线的第一步（用户 2026-12-21 同意开始）。soft-A 里海绵（4 g）拇指 4 N 都掉、8 N 才拿住，小面包 4 N、捏捏玩具 8 N；以前的 FEM 面包（W1–W3）也要 6–8 N。按重量和摩擦 0.8 算，海绵只要约 0.03 N，差了上百倍，像是仿真设置的问题。不先查清楚，把分力器接进 FEM 也没意义。

每个软物体、每种设置一批，拇指力 0.5 / 1 / 2 / 4 N 各一个 env，同一个 AO 手势，不抖动：

| 设置 | 改了什么 |
|---|---|
| base | 同 soft-A（摩擦 0.8，仿真步长 1/300 s，力读数来自关节冲量） |
| friction | 物体和手的摩擦都调到 2 |
| dt | 仿真步长减半（1/600 s） |
| servo | 力读数改用电机力矩（控制器按它来夹） |

表里另外列出局部最大压缩应变（`strain`），用来以后决定怎么判压坏（整体形变 d 在 soft-A 里从没过 10%）。

#### 规则

1. censor-G 先跑完（两个都用 GPU）。
2. 先 `git pull`，严格按顺序执行，输出用 `tee` 写进 `outputs/risk_mvp/task_logs_soft`。某一步失败时**不要修改代码**：记下来，继续其他步骤，最后照常上传。
3. 跑完按 `AGENTS.md` 在 `tasks_5090/STATUS.md` 末尾追加一行，再上传。

#### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
L=outputs/risk_mvp/task_logs_soft; B=outputs/risk_mvp/soft_B
mkdir -p $L && rm -f $L/* && rm -rf $B
.venv/bin/python -m pytest -q risk_mvp/tests/test_soft_phone.py 2>&1 | tail -n 2 | tee $L/0_tests.log   # 4 passed
.venv/bin/python risk_mvp/frontend/soft_phone.py diag --out $B 2>&1 | tee $L/1_diag.log
```

某一批失败（看 `$B/<物体>_<设置>.log` 最后几行）：记下来，其他照跑。只重跑失败的加 `--objects ph_xxx --configs xxx`（已完成的会跳过），最后用 `soft_phone.py diag-table --out $B` 重新出表。

#### 上传

```bash
echo "$(date -u '+%F %H:%M') | 5090 | soft-B | 完成 | tmp-soft-results/soft_B | <一句话>" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-soft-results bash risk_mvp/share.sh outputs/risk_mvp/soft_B outputs/risk_mvp/task_logs_soft
```

#### 我会看什么

1. 哪种设置能让 0.5–2 N 拿起这 3 个物体。都不行的话，看手指什么时候失去接触（`touch frac`）。
2. 冲量读数和电机力矩读数差多少（同样的目标力，实际夹得多紧）。
3. 局部压缩应变随力怎么涨，为判坏标准做准备。


## 暂停的任务（不要执行）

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

