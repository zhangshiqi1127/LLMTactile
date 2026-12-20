# 5090 任务：ForceBelief 线（新物体）

> 本文件放 ForceBelief（CensorBayes + 分配器）在 48 个物体上的任务。老的风险模型线任务在 `tasks_5090/TASK_risk.md`（不改），抓取线在 `tasks_5090/TASK_grasp.md`。
> **2026-12-15 起仓库不再跟踪 `configs/v1/objaverse_assets/`**（13 个 Objaverse 模型，约 40 MB，提交 f3f3b69）。`git pull` 会把这些文件从工作目录删掉；任务里 pull 之后加一行（同 `TASK_grasp.md`），从上一个提交把它们取回本机（取回后仍不被跟踪）。软体抓取和面包、纸杯、玻璃杯、茶杯、灯泡、鹅蛋都要用它们。
> 编号带 `censor`。结果上传到 `tmp-censor-results/`（`DEST=tmp-censor-results bash risk_mvp/share.sh ...`），日志放 `outputs/risk_mvp/task_logs_censor`。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务

### 2026-12-20-censor-D：修好分力器、改了薯片和蛋糕纸托的阈值后，重采数据、重训翻译器、重比三种做法

- 发布者：云端 Claude 会话（ForceBelief 线）
- 执行者：5090 上的 agent（或你本人）

#### 目的（约 70 分钟，不用编码 agent，不问 Astra）

和 censor-C 相比改了两处，所以数据、翻译器、比较都要重来（Astra 的等级和数字不变，直接用 censor-C 本机的）：

1. **阈值**（用户定，提交 1145e78）：薯片 0.2–6 N → **0.2–2 N**，蛋糕纸托 0.5–5 N → **0.5–2.5 N**（`phone15.DAMAGE_OVERRIDE_N`）。
2. **分力器三个问题**（`slip_reflex.py`，对所有分力器模式生效）：
   - 两指捏：两个点接触挡不住绕两指连线的力矩，以前每次都解不出来。现在两指时，把重力作用点投影到两指连线上，绕连线的那部分力矩交给指腹的扭转摩擦。
   - 合拢：以前分力器接管之前，手指按程序默认力合拢（比如 2 N 压在 0.5 N 的纸托上）。现在每根手指合拢时不超过信念给的"安全力"（这根手指分到的风险预算 5% ÷ 手指数 对应的力）。
   - 最低力：从固定 0.3 N 改成 min(0.3 N, 安全力)。

软物体（海绵、小面包、捏捏玩具）这次仍按刚体仿真，表里标"按刚体仿真"。

#### 规则

1. 先 `git pull`，严格按顺序执行，输出用 `tee` 写进 `outputs/risk_mvp/task_logs_censor`。某一步失败时**不要修改代码**：记下来，继续其他步骤，最后照常上传。
2. 不要设置 `FRONTEND_HOLD_K`。
3. 跑完按 `AGENTS.md` 在 `tasks_5090/STATUS.md` 末尾追加一行，再上传。

#### 准备

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
unset FRONTEND_HOLD_K
L=outputs/risk_mvp/task_logs_censor; C=outputs/risk_mvp/censor_C; D=outputs/risk_mvp/censor_D; POL=risk_mvp/frontend/policies/agent_AO.py
mkdir -p $L && rm -f $L/* && rm -rf $D && mkdir -p $D/astra
cp $C/astra/grades.json $D/astra/grades.json && cp $C/astra_numbers.json $D/astra_numbers.json
ls $D/astra/grades.json $D/astra_numbers.json | tee $L/0_inputs.txt                                   # 两个都要在
md5sum $POL | tee -a $L/0_inputs.txt                                                                  # a976d4b7...
.venv/bin/python -c "from risk_mvp.frontend import phone15 as P; o=P.phone_objects(); print({k: o[k]['damage_N'] for k in ('ph_crisps','ph_cupcake_box')})" | tee -a $L/0_inputs.txt   # [0.2, 2.0] 和 [0.5, 2.5]
.venv/bin/python -m pytest -q risk_mvp/tests/test_censor_c.py risk_mvp/tests/test_frontend.py 2>&1 | tail -n 3 | tee $L/0_tests.log   # 76 passed
```

#### 1. 采数据（约 20 分钟）

和 censor-C 一样，8 档拇指力，四路并行：

```bash
L=outputs/risk_mvp/task_logs_censor; D=outputs/risk_mvp/censor_D; POL=risk_mvp/frontend/policies/agent_AO.py
run_level() { .venv/bin/python risk_mvp/frontend/censor_c.py run --level $1 -- run --policy $POL --split phone_train --seed 0 --damage --out $D/data/L$1 > $L/1_L$1.log 2>&1; }
for x in 0.25 0.5 1 2; do run_level $x & done; wait
for x in 4 8 16 32; do run_level $x & done; wait
tail -n 2 $L/1_L*.log
ls $D/data/*/results.json | wc -l | tee $L/1_runs.txt                                 # 8
```

#### 2. 训练翻译器（约 10 分钟）

```bash
L=outputs/risk_mvp/task_logs_censor; D=outputs/risk_mvp/censor_D
.venv/bin/python risk_mvp/frontend/censor_c.py train --data $D/data --grades $D/astra/grades.json --out $D/translator 2>&1 | tee $L/2_train.log
.venv/bin/python risk_mvp/frontend/censor_c.py props --grades $D/astra/grades.json --belief $D/translator/belief.json --astra-numbers $D/astra_numbers.json --out $D/props 2>&1 | tee $L/2_props.log
```

#### 3. 比较三种做法（约 30 分钟）

等级查表也要重跑（薯片、纸托的阈值变了）：

```bash
L=outputs/risk_mvp/task_logs_censor; D=outputs/risk_mvp/censor_D; POL=risk_mvp/frontend/policies/agent_AO.py
CC="risk_mvp/frontend/censor_c.py run"
for sp in train test; do
  S=$([ $sp = test ] && echo phone_test || echo phone_train)
  H=$([ $sp = test ] && echo 1 || echo 0)
  FRONTEND_HOLDOUT=$H .venv/bin/python $CC --grades $D/astra/grades.json -- run --policy $POL --split $S --damage --out $D/eval/grade_table_$sp > $L/3_grade_table_$sp.log 2>&1 &
  FRONTEND_HOLDOUT=$H .venv/bin/python $CC -- run --policy $POL --split $S --damage --hold moduleB_fb --astra $D/props/translator.json --out $D/eval/translator_$sp > $L/3_translator_$sp.log 2>&1 &
  FRONTEND_HOLDOUT=$H .venv/bin/python $CC -- run --policy $POL --split $S --damage --hold moduleB_fb --astra $D/props/astra_x4.json --out $D/eval/astra_x4_$sp > $L/3_astra_x4_$sp.log 2>&1 &
done
wait
tail -n 2 $L/3_*.log
E=$D/eval
.venv/bin/python risk_mvp/frontend/phone15.py table --runs grade_table_test=$E/grade_table_test translator_test=$E/translator_test astra_x4_test=$E/astra_x4_test grade_table_train=$E/grade_table_train translator_train=$E/translator_train astra_x4_train=$E/astra_x4_train --out $E/table 2>&1 | tee $L/3_table.log
```

某一路报错（比如读 URDF 失败）就用原命令重跑那一路，再重新生成表。

#### 上传

censor-C 的结果一起传，`tmp-censor-results/` 会整个替换：

```bash
echo "$(date -u '+%F %H:%M') | 5090 | censor-D | 完成 | tmp-censor-results/censor_D | <一句话>" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-censor-results bash risk_mvp/share.sh outputs/risk_mvp/censor_D outputs/risk_mvp/censor_C outputs/risk_mvp/task_logs_censor
```

#### 我会看什么

1. 两指捏的物体（香蕉、饼干、薯片、文具盒、海绵）还会不会"解不出来"，拿住和压坏怎么变。
2. 薯片、蛋糕纸托在新阈值下，三种做法各给多大的力，压坏有没有降下来。
3. 翻译器和 Astra ×4 在训练、测试物体上的差别。

### 2026-12-20-soft-A：3 个软物体在 FEM 里按形变判压坏（**censor-D 跑完再跑**）

- 发布者：云端 Claude 会话（ForceBelief 线）
- 执行者：5090 上的 agent（或你本人）

#### 目的（约 1.5 小时，GPU，不用编码 agent，不问 Astra）

按 `AGENTS.md`：端到端测试时海绵、小面包、捏捏玩具要按软物体（FEM）仿真，形变 d 超过 10% 算压坏（用户定）。这是第一次在 FEM 里测这 3 个，新脚本 `risk_mvp/frontend/soft_phone.py`（`soft_grasp.py`、`soft_e2e.py` 只打补丁，不改）：

- **物体**：`phone15 prepare` 写的模型（放稳的姿态），E、ν、密度取资产清单（海绵 18 kPa，小面包 13 kPa，捏捏玩具 20 kPa）。
- **抓取**：agent_AO 按物体表面点规划手势，流程同 W3（从 12 cm 上方下降，环指、小指在力手指碰到后再合）。两指捏（AO 捏海绵）也支持。
- **力**：每个物体一批，每个 env 一个拇指力 T（三指时食指 = 中指 = T/2，两指时食指 = T）：
  - 扫描 0.5 / 1 / 2 / 4 / 8 N：看形变多大力时过 10%，多大力能拿起来；
  - 三种做法（等级查表、翻译器、Astra ×4）：各用它在 censor-D 刚体仿真里给这个物体的拇指力（中位数），各 3 次（手掌位置抖 ±3 mm）。
  - 这是**回放**：分力器是在刚体仿真里算的力，FEM 里不再在线分力。表里照此标明。

#### 规则

1. **censor-D 先跑完**（要用 `outputs/risk_mvp/censor_D/eval/*_train/results.json`）。
2. 先 `git pull`，严格按顺序执行，输出用 `tee` 写进 `outputs/risk_mvp/task_logs_soft`。某一步失败时**不要修改代码**：记下来，继续其他步骤，最后照常上传。
3. 跑完按 `AGENTS.md` 在 `tasks_5090/STATUS.md` 末尾追加一行，再上传。

#### 准备

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
L=outputs/risk_mvp/task_logs_soft; S=outputs/risk_mvp/soft_A; D=outputs/risk_mvp/censor_D
mkdir -p $L && rm -f $L/* && rm -rf $S
ls risk_mvp/assets/ycb/ph_{sponge,mini_bread,squeeze_toy}/google_16k/textured.obj $D/eval/{grade_table,translator,astra_x4}_train/results.json | tee $L/0_inputs.txt   # 6 个都要在
.venv/bin/python -m pytest -q risk_mvp/tests/test_soft_phone.py 2>&1 | tail -n 2 | tee $L/0_tests.log   # 3 passed
.venv/bin/python -c "
from risk_mvp.frontend import phone15 as P, soft_phone as S
P.install()
for s in P.SOFT_IDS: print(s, S.material(s), S.plan_fingers(s), 'fingers', S.env_list('$D/eval', s))
" 2>&1 | tee $L/0_plan.log
```

`0_plan.log` 每个物体一行：材料、AO 用几根力手指、14 个 env 的拇指力。

#### 1. FEM 抓取（约 1.5 小时）

```bash
L=outputs/risk_mvp/task_logs_soft; S=outputs/risk_mvp/soft_A; D=outputs/risk_mvp/censor_D
.venv/bin/python risk_mvp/frontend/soft_phone.py run --rigid $D/eval --out $S 2>&1 | tee $L/1_run.log
```

某个物体失败（看 `$S/<物体>.log` 最后几行）：记下来，其他物体照跑。只重跑失败的物体时加 `--objects ph_xxx`（已完成的会跳过），最后用 `soft_phone.py table --out $S` 重新出表。

#### 上传

```bash
echo "$(date -u '+%F %H:%M') | 5090 | soft-A | 完成 | tmp-soft-results/soft_A | <一句话>" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-soft-results bash risk_mvp/share.sh outputs/risk_mvp/soft_A outputs/risk_mvp/task_logs_soft
```

#### 我会看什么

1. 3 个物体各自的形变随力怎么涨，多大力过 10%，多大力能拿起来（扫描那 5 个）。
2. 三种做法回放的力在 FEM 里是拿住、压坏还是掉落。
3. FEM 里的质量和清单质量差多少（模型重新铺面后体积会变 ~10%）。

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

