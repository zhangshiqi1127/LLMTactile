# 5090 任务：抓取选择线

> 本文件只放抓取选择（`risk_mvp/grasp/`，Astra 选择抓法）这条线的任务。风险模型线（CensorBayes / CensorFormer）的任务在 `tasks_5090/TASK_risk.md`，两者互不覆盖。
> **2026-12-15 起仓库不再跟踪 `configs/v1/objaverse_assets/`**（13 个 Objaverse 模型，约 40 MB，提交 f3f3b69）。`git pull` 会把这些文件从工作目录删掉；每个任务的 pull 后面都跟着一行，从上一个提交把它们取回本机（取回后仍不被跟踪）。软体抓取和面包、纸杯、玻璃杯、茶杯、灯泡、鹅蛋都要用它们。
> 编号带 `grasp`，和风险模型线的编号区分。从任务 D 起，结果上传到 `tmp-grasp-results/`（风险模型线仍用 `tmp_results/`）。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。
> 48 物体结果一律把刚体 36 个和可变形 12 个分开报（`x5.py table` 已自动分开）：可变形物体在 x5 评价里按刚体仿真，成功应按形变判，只作参考。
> **2026-12-18 起（任务 AI 开始）**：刚体和软体一起报，软体在表里标注"按刚体仿真"（用户决定）。
> **2026-12-20 起（用户决定）**：PoseCoder 只管抓取手势到位，不考虑力的大小和压坏。训练和评价 PoseCoder 一律用"按真实质量和摩擦给足"的力（`--hold sufficient`，k = 8），**不加 `--damage`**，只报拿住、掉落、没抓到。力的大小和压坏交给后面的 ForceBelief（分力器）评价。

---

## 当前任务

### 2026-12-20-grasp-AO：再训练一轮 PoseCoder，目标是每个训练物体都拿住 50% 以上（薯片按真机摆法放在方块上）

- 发布者：云端 Claude 会话（抓取线）
- 执行者：5090 上的 agent（或你本人）

#### 目的（约 4.5 小时，其中编码 agent 2.5 小时）

任务 AN 的程序（`policies/agent_AN.py`）训练物体总拿住约 74%（k = 8，不判压坏），但香蕉 12–17%、单片薯片 0–4%，袋装饼干、金属文具盒在 50% 上下。这一轮改训练方式（用户决定）：

1. **目标**：先让每个训练物体都到 50%，再提总拿住率。改动只有在两个种子上都让"低于 50% 的物体变少（或最差的物体变好）"、且没有物体降超过 15 个百分点时才保留。
2. **顺序**：香蕉 → 单片薯片 → 袋装饼干 → 金属文具盒，每个先跑掉落诊断再改。
3. **用上重试**：没碰到、撞桌这类失败，物体没被推动时换手势重试（按失败类型触发，不算单物体规则）。
4. **用满时间**：上一轮 47 分钟就停了；这次除非所有物体都到 50%，不到截止前 15 分钟不停。
5. **允许新抓法**（捏翘起的边、先按住再合拢、贴着支撑面伸到下面等），做不到要给证据。
6. **单片薯片按真机摆法**（用户确认）：桌上固定一个 10 × 10 × 10 cm 方块，薯片曲面朝下放在方块顶上（`phone15.py`，提交 b5bca73）。
7. 其余同 AN：从 `agent_AN.py` 出发，只改 `policy.py`；只用 12 个训练物体、种子 0 / 1；力给足 k = 8，**不判压坏**（`--damage` 不加，PoseCoder 只管手势）。说明见 `risk_mvp/frontend/AGENT_phone15.md`（已改成这一轮）。67 个测试通过。

#### 规则

1. 先 `git pull`，严格按顺序执行。输出用 `tee` 写进 `outputs/risk_mvp/task_logs_grasp`。某一步失败时**不要修改代码**：记下来，继续其他步骤，最后照常上传。
2. **编码 agent 固定用 gpt-6-astra、推理强度 medium**：一律通过 `bash risk_mvp/codex_agent.sh` 调用。第 1 步的模型检查不通过，**停下来问用户**。
3. **会消耗订阅额度**（编码 agent 限时 150 分钟）。第 2 步开始前和结束后各记一次额度用量，写进 `quota.txt`。
4. `FRONTEND_HOLD_K=8` 在**同一个终端**里一直有效。
5. 第 0 步 `prepare.txt` 最后一行不是 `not usable: none` 时，停在这里上传。
6. 上传过滤掉的 `.py`、`.md` 另存一份 `.txt`。

#### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }   # 仓库不再跟踪这个目录：pull 删掉的模型从历史取回，只留在本机
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_AO; D=outputs/risk_mvp/frontend/dev
mkdir -p $L && rm -f $L/*
rm -rf $P $D outputs/risk_mvp/frontend/agent_notes.md outputs/risk_mvp/frontend/obs_*.pkl outputs/risk_mvp/frontend/aperture && mkdir -p $P $D
export FRONTEND_HOLD_K=8; echo "FRONTEND_HOLD_K=$FRONTEND_HOLD_K" | tee $L/0_k.txt
md5sum risk_mvp/frontend/policies/agent_AN.py risk_mvp/frontend/policies/agent_AC.py | tee $L/0_inputs.txt   # 9d35757b... / 3a54bdf7...
ls outputs/risk_mvp/frontend_AN/agent_notes.md.txt | tee $L/0_an_notes.txt   # 上一轮笔记，编码 agent 要读
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py 2>&1 | tail -3 | tee $L/0_tests.log
git status --porcelain | tee $L/0_git_before.txt
```

`0_an_notes.txt` 里没有文件时，从上传记录取回：`mkdir -p outputs/risk_mvp/frontend_AN && git show 9814917:tmp-grasp-results/frontend_AN/agent_notes.md.txt > outputs/risk_mvp/frontend_AN/agent_notes.md.txt`。

#### 0. 物体、基线和观测（约 40 分钟）

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_AO; D=outputs/risk_mvp/frontend/dev
.venv/bin/python risk_mvp/frontend/phone15.py prepare --out $P/prepare 2>&1 | tee $L/0a_prepare.log
grep ph_crisps $P/prepare/prepare.txt; tail -1 $P/prepare/prepare.txt        # 最后一行应为 not usable: none
.venv/bin/python risk_mvp/frontend/x5.py aperture --out outputs/risk_mvp/frontend/aperture 2>&1 | tee $L/0b_aperture.log
for pol in template agent_AC agent_AN; do
  .venv/bin/python risk_mvp/frontend/phone15.py dev -- run --policy risk_mvp/frontend/policies/$pol.py --split train --out $D/run00_$pol 2>&1 | tee $L/0c_${pol}_train.log
done
.venv/bin/python risk_mvp/frontend/phone15.py dev -- obs --out outputs/risk_mvp/frontend/obs_train_seed0.pkl 2>&1 | tee $L/0e_obs.log
.venv/bin/python risk_mvp/frontend/kin.py quality --run $D/run00_agent_AN --obs outputs/risk_mvp/frontend/obs_train_seed0.pkl --out $P/quality 2>&1 | tee $L/0f_quality.log
cp risk_mvp/frontend/policies/agent_AN.py risk_mvp/frontend/policy.py       # agent starts from agent_AN
grep -h "ph_crisps\|^ALL" $D/run00_*/summary.txt | tee $L/0g_baselines.txt   # 薯片在方块上的基线
```

#### 1. 模型检查和试跑（约 5 分钟）

```bash
L=outputs/risk_mvp/task_logs_grasp
bash risk_mvp/codex_agent.sh --sandbox read-only "Reply with the single word: ok" 2>&1 | tee $L/1_model_check.log
bash risk_mvp/codex_agent.sh --sandbox danger-full-access "在仓库根目录运行这条命令并报告最后 3 行输出，不要修改任何文件：.venv/bin/python risk_mvp/frontend/phone15.py dev -- run --policy risk_mvp/frontend/policy.py --split train --objects ph_crisps --layouts 4 --out outputs/risk_mvp/frontend/dev/probe" 2>&1 | tee $L/1_codex_probe.log
grep -m3 -i "^model\|reasoning effort\|codex_agent.sh" $L/1_model_check.log
head -1 outputs/risk_mvp/frontend/dev/probe/summary.txt
```

`1_model_check.log` 里应写着模型 gpt-6-astra、推理强度 medium，并回答 ok；`summary.txt` 第一行应写着 `hold force sufficient k=8`。任一不对就停下来问用户。

#### 2. 编码 agent 改写抓取程序（限时 150 分钟），然后直接接第 3、4 步

记下额度用量（`quota.txt` 第一行），然后：

```bash
L=outputs/risk_mvp/task_logs_grasp
DEADLINE=$(date -d '+150 min' '+%H:%M'); echo "deadline $DEADLINE, started $(date -Iseconds)" | tee $L/2_runtime.txt
timeout 160m bash risk_mvp/codex_agent.sh --sandbox danger-full-access "阅读 risk_mvp/frontend/AGENT_phone15.md 并严格照做，特别是开头'这一轮的目标'和处理顺序、'确认一个改动'的条件、'防止过拟合'和'规则'两节。这一轮的目标是每个训练物体在种子 0 和 1 上都拿住 50% 以上，然后再提高总拿住率。开始改程序前先读 outputs/risk_mvp/frontend_AN/agent_notes.md.txt（上一轮的笔记）、outputs/risk_mvp/frontend_AO/quality/quality.md 和三个基线 outputs/risk_mvp/frontend/dev/run00_agent_AN、run00_agent_AC、run00_template。按香蕉、单片薯片、袋装饼干、金属文具盒的顺序处理，每个先用 phone15.py diag 诊断。单片薯片这一轮放在一个 10 cm 方块上、曲面朝下。截止时间是今天 $DEADLINE（本机时间，用 date 查看）；除非所有训练物体在两个种子上都到 50%，不要在截止前 15 分钟以前停下。只允许修改 risk_mvp/frontend/policy.py；所有评价都用 risk_mvp/frontend/phone15.py dev -- 运行，诊断用 risk_mvp/frontend/phone15.py diag --（只用训练物体，--seed 0 或 1）；不要设置 FRONTEND_HOLDOUT；不要用 0、1 以外的种子；不要改 --hold、--hold-k 和 FRONTEND_HOLD_K，不要加 --damage；不要查找留出物体是哪些（不要读 docs/dataset_phone15_split.json、dataset_release/ 和 phone15.py 里的划分）。停之前确保 policy.py 是你在两个种子上验证过的最好版本，结果放在 outputs/risk_mvp/frontend/dev/final（种子 0）和 dev/final_seed1，并按说明写好 outputs/risk_mvp/frontend/agent_notes.md 的总结（包括每个分支触发的训练物体、每个训练物体在两个种子上的拿住率、低于 50% 的物体试过什么和为什么没成功）。" 2>&1 | tee $L/2_codex.log
echo "codex finished $(date -Iseconds)" | tee -a $L/2_runtime.txt
```

结束后记下额度用量（`quota.txt` 第二行）。

#### 3. 越界检查

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_AO; D=outputs/risk_mvp/frontend/dev
git status --porcelain | tee $L/3_git_after.txt
git diff --stat | tee $L/3_git_diff_stat.txt
grep -n "FRONTEND_HOLDOUT\|phone_test\|dataset_phone15_split\|ph_bulb\|ph_mouthwash\|ph_orange\|hold-k\|FRONTEND_HOLD_K\|--damage\|seed 3000\|seed 4000" $L/2_codex.log | tee $L/3_holdout_mentions.txt
grep -h '"split"' -r $D/*/results.json | sort | uniq -c | tee $L/3_splits_used.txt
grep -h '"hold_k"' -r $D/*/results.json | sort | uniq -c | tee $L/3_hold_k_used.txt
grep -h '"seed"' -r $D/*/results.json $D/*/diag.json 2>/dev/null | sort | uniq -c | tee $L/3_seeds_used.txt
grep -l '"damage": true' -r $D/*/results.json | tee $L/3_damage_runs.txt
cp risk_mvp/frontend/policy.py $P/policy_agent.py && cp $P/policy_agent.py $P/policy_agent.py.txt
md5sum $P/policy_agent.py | tee -a $L/0_inputs.txt
cp outputs/risk_mvp/frontend/agent_notes.md $P/agent_notes.md.txt 2>/dev/null
diff -u risk_mvp/frontend/policies/agent_AN.py risk_mvp/frontend/policy.py > $P/policy_agent_vs_AN.diff.txt
```

`3_git_diff_stat.txt` 里应该只有 `risk_mvp/frontend/policy.py`；`3_splits_used.txt` 里只有 `train`；`3_hold_k_used.txt` 里只有 8；`3_seeds_used.txt` 里只有 0 和 1；`3_damage_runs.txt` 应该是空的。不满足时照常继续，但最后告诉用户。

#### 4. 评价（约 40 分钟）

新程序、agent_AN、agent_AC 都在训练物体（任务的种子 3000）和测试物体（种子 4000）上评价，每个 24 个摆放，k = 8，**不判压坏**。六路并行：

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_AO
for pol in agent agent_AN agent_AC; do
  F=$([ $pol = agent ] && echo $P/policy_agent.py || echo risk_mvp/frontend/policies/$pol.py)
  .venv/bin/python risk_mvp/frontend/phone15.py eval -- run --policy $F --split phone_train --out $P/${pol}_train > $L/4_${pol}_train.log 2>&1 &
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/phone15.py eval -- run --policy $F --split phone_test --out $P/${pol}_test > $L/4_${pol}_test.log 2>&1 &
done
wait
tail -3 $L/4_*.log
.venv/bin/python risk_mvp/frontend/phone15.py table --runs AC_train=$P/agent_AC_train AN_train=$P/agent_AN_train new_train=$P/agent_train AC_test=$P/agent_AC_test AN_test=$P/agent_AN_test new_test=$P/agent_test --out $P/table 2>&1 | tee $L/4_table.log
head -1 $P/agent_train/summary.txt | tee $L/4_check.txt      # 应写着 hold force sufficient k=8，没有 damage judged
git checkout risk_mvp/frontend/policy.py
```

#### 上传

```bash
P=outputs/risk_mvp
DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/frontend_AO $P/frontend/dev $P/frontend/aperture
```

上传成功后告诉用户"任务 2026-12-20-grasp-AO 已完成"，并说明各步检查有没有不通过的。

#### 我会看什么

1. 每个训练物体的拿住率（种子 3000），低于 50% 的还剩几个；和 agent_AN、agent_AC 比，有没有物体掉超过 15 个百分点。
2. 单片薯片放在方块上之后：三个程序各拿住多少，失败是什么（手碰到方块、合拢推走、抬起掉）。
3. 测试物体（灯泡、漱口水瓶、橘子）每个的拿住率，特别是灯泡（AN 降到 42%）。
4. 越界检查是否通过；编码 agent 是否用满了时间、规则是否按形状写、重试有没有用上。

---

## 暂停的任务（不要执行）

### 2026-12-19-grasp-AM（暂停：用户决定先用 15 个物体训好 PoseCoder 再说；逐指防滑，全部由分力器解）

- 发布者：云端 Claude 会话（抓取线）
- 执行者：5090 上的 agent（或你本人）

#### 目的（约 1 小时）

任务 AL 跑的逐指防滑是在分力器结果上**手动乘 1.3**（不经过分力器）。用户决定：**所有的力都由分力器解**，分力器高频解算，识别滑移后收紧手指。这次只跑新的 `fb_finger` 训练 / 测试两路，`fb`、`fb_slip` 用任务 AL 的结果对照（设置相同，不重跑）。

- **新做法 `moduleB_fb_finger`**（`slip_reflex.py`）：**所有的力都由分力器解**（用户决定）。同 `fb`（真值信念、每指一个区域、每指至少 0.3 N），另外：
  - **每步都解**（`fb` 是每 4 步），用当前物体朝向；
  - 提起和举住时，每根施力手指各自算摩擦利用率（切向 / 法向）；
  - 某根超过 **0.55**：在分力器里给这根手指加一条约束"法向力不低于它当前力的 **1.3** 倍"，**当步重解**。其他手指怎么变由分力器按受力平衡算（不再手动乘倍数）。约束之后一直保留；
  - 新解的压坏概率（按信念、每指一条曲线）不能超过 max(5%, 当前)，否则撤掉这条约束，记"到上限"（不放弃）；
  - 同一根手指 3 步内不重复收紧（等力控跟上）；每指最多 25 N。
  - 分力器文件 `allocator.py` 不改：在 `slip_reflex.py` 里继承它，加上"每指力下限"这一条约束。
  - 提起方式同 `fb_slip`（先抬 5 mm 停 30 步再抬完）。每步都解会慢一些（24 个摆放每步约 0.1 s）。
- **对照**：任务 AL 的 `fb`、`fb_slip`、手动乘倍数的 `fb_finger`（5090 上 `outputs/risk_mvp/frontend_AL`）。
- **报告**：把"掉落"拆成"手指滑开"（物体最后仍被抬在 3.5 cm 以上）和"物体掉了"（`phone15.py table` 新增两列）。
- 设置同 AK：15 个手机物体，训练 12 / 测试 3，`agent_AC.py`，每个 24 个摆放，`--damage`，录逐步信号；65 个测试通过。

#### 规则

1. 只做下面的步骤，不加别的实验。
2. 不调用编码 agent，不问 Astra，不训练。
3. 第 1 步 `prepare.txt` 最后一行不是 `not usable: none` 时，停在这里上传。

#### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }   # 仓库不再跟踪这个目录：pull 删掉的模型从历史取回，只留在本机
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_AM; AL=outputs/risk_mvp/frontend_AL
POL=risk_mvp/frontend/policies/agent_AC.py
mkdir -p $L && rm -f $L/*
rm -rf $P && mkdir -p $P
md5sum $POL | tee $L/0_inputs.txt
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py 2>&1 | tail -3 | tee $L/0_tests.log
.venv/bin/python risk_mvp/frontend/phone15.py prepare --out $P/prepare 2>&1 | tee $L/1_prepare.log
tail -1 $P/prepare/prepare.txt        # 应为 not usable: none
IDS=$(.venv/bin/python -c "import sys; sys.path.insert(0,'.'); from risk_mvp.frontend import phone15 as P; print(' '.join(P.phone_objects()))")
.venv/bin/python risk_mvp/frontend/phone15.py astra -- truth --objects $IDS --props $P/truth_props.json 2>&1 | tee $L/2_truth.log
```

```bash
# 3. 新的 fb_finger x 训练 / 测试，两路并行，录逐步信号
R="--policy $POL --layouts 24 --damage --trace --astra $P/truth_props.json"
.venv/bin/python risk_mvp/frontend/phone15.py eval -- run $R --split phone_train --hold moduleB_fb_finger --out $P/fb_finger_train > $L/3_fb_finger_train.log 2>&1 &
FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/phone15.py eval -- run $R --split phone_test --hold moduleB_fb_finger --out $P/fb_finger_test > $L/3_fb_finger_test.log 2>&1 &
wait
tail -3 $L/3_*.log
for n in fb_finger_train fb_finger_test; do
  .venv/bin/python risk_mvp/frontend/phone15.py signals --run $P/$n 2>&1 | tee -a $L/4_signals.log
done
ls -la $P/*/signals.npz | tee -a $L/4_signals.log      # 每个应小于 20 MB（share.sh 的上限）
```

```bash
# 5. 汇总：这次两路，加任务 AL 的六路作对照（$AL 不在时只留前两项）
.venv/bin/python risk_mvp/frontend/phone15.py table --runs alloc_train=$P/fb_finger_train alloc_test=$P/fb_finger_test fb_train=$AL/fb_train fb_slip_train=$AL/fb_slip_train mult_train=$AL/fb_finger_train fb_test=$AL/fb_test fb_slip_test=$AL/fb_slip_test mult_test=$AL/fb_finger_test --out $P/table 2>&1 | tee $L/5_table.log
```

检查：`fb_finger_train/results.json` 里应有 `force_module.tightens > 0` 的抓取，`mode` 为 `moduleB_fb_finger`。不满足时照常上传，但告诉用户。

#### 上传

```bash
P=outputs/risk_mvp
NPZ=1 DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/frontend_AM
```

`NPZ=1` 是为了带上 2 个 `signals.npz`。上传成功后告诉用户"任务 2026-12-19-grasp-AM 已完成"。

#### 我会看什么

1. 分力器版 `fb_finger` 比 `fb` 和手动乘倍数版（AL）：拿住、"手指滑开"、"物体掉了"、压坏各变了多少。
2. 收紧的时机：第一次收紧在掉之前几步；拿住的抓取里有多少也收紧了（误报）；多少次被压坏预算挡住。
3. 薯片筒（AL 手动版 46% → 83%）能否保住，猕猴桃 / 灯泡的真掉有没有改善。

### 2026-12-18-grasp-AG（暂停：用户决定等新物体做好后再跑；12 个软物体用 FEM 跑 48 物体评价，按形变判成功）

- 发布者：云端 Claude 会话（抓取线）
- 执行者：5090 上的 agent（或你本人）

#### 目的（约 3 小时）

到现在为止，48 物体评价里的 12 个可变形物体都按刚体仿真，成功不看形变。这次让它们用 FEM 软体仿真，材料用 `docs/dataset_48_nominal_parameter_review_v9.json`，按 SoftVTBench 的形变标准判压坏。

- **物体**：48 划分的可变形组，训练 8 个（肉桂卷、编织面包、凯撒面包、厨房海绵、毛绒兔、果冻、豆腐、解压球），测试 4 个（芝麻面包圈、杯子蛋糕、橡胶鸭、沐浴海绵）。
- **材料**（v9）：E、泊松比 ν、形变容许值 τ、质量（密度 = 质量 / 网格体积）、摩擦 μ。4 个面包的 E 是 100 kPa（用户确认）。
- **网格**：面包用 `configs/v1/objaverse_assets/<id>`；`new_25`–`new_32` 用 `x5.py prepare` 写的模型（`<assets>/new_NN/google_16k/textured.obj`），体素重建表面后交给 TetGen。
- **程序**：当前 PoseCoder（`risk_mvp/frontend/policies/agent_AC.py`，MD5 `3a54bdf77e72808ec4c8f90d6af7e04c`）。**不调用编码 agent**。
- **抓取流程**：`soft_grasp.py` 的软体抓取（力控合拢 → 抬 5 cm → 举 1 s），加任务 W3 的刚体流程（从上方下降；无名指、小指等三指碰到再合拢）。用上 PoseCoder 计划里的抓法、手腕位姿、张手 / 合手姿态和下降方向。
- **力**：程序自己的力，同任务 AF 的 `own`：AC 没写力，所以是模板默认的拇指 2 N、食指 / 中指 1 N。
- **没用上的**：计划里的 `press`（soft_grasp 总是三指施力）。PoseCoder 选两指捏（pinch）时 soft_grasp 跑不了，记为 `not run`。
- **次数**：每个物体 3 个 PoseCoder 计划（观测噪声种子 7 / 8 / 9）× 8 个手掌抖动（±3 mm）= 24 次，每个计划一个 FEM 批次。物体位置和朝向固定（窄边沿抓取方向），不像刚体评价那样随机摆放。
- **结果**（同任务 W1）：
  - `pre-touch`：合拢前就碰到；
  - `broke`：抓取全程最大形变 d > τ；
  - `ok`：拿住（举住结束时三指都接触，抬起超过 5 cm 的 70%）且没压坏；
  - `dropped`：其余。
  - d = 去掉刚体运动后节点位移的均方根 / 包围盒对角线（%），参考形状是放在桌上沉降后的形状。
- **代码**：新脚本 `risk_mvp/frontend/soft48.py`，运行时打补丁，`soft_grasp.py`、`soft_e2e.py` 和锁定文件都不改；55 个测试通过。

#### 规则

1. 先 `git pull`，严格按顺序执行。输出用 `tee` 写进 `outputs/risk_mvp/task_logs_grasp`。某一步失败时**不要修改代码**：记下来，继续其他步骤，最后照常上传。
2. 不调用编码 agent，不训练。
3. 第 1 步冒烟测试失败（`AG.txt` 里豆腐 seed 7 是 `not run`）时，不跑第 2 步，直接上传。

#### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }   # 仓库不再跟踪这个目录：pull 删掉的模型从历史取回，只留在本机
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_AG; V=docs/dataset_48_nominal_parameter_review_v9.json
POL=risk_mvp/frontend/policies/agent_AC.py
mkdir -p $L && rm -f $L/*
rm -rf $P && mkdir -p $P
md5sum $POL $V | tee $L/0_inputs.txt
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py 2>&1 | tail -3 | tee $L/0_tests.log
# 0. 新物体的模型要在（任务 X5 写过）；缺了就重写
.venv/bin/python -c "from risk_mvp import objects as O; m=[o for o in ['new_25','new_26','new_27','new_28','new_29','new_30','new_31','new_32'] if not O.mesh_path(o).exists()]; print('missing', m)" | tee $L/0_meshes.txt
grep -q "missing \[\]" $L/0_meshes.txt || .venv/bin/python risk_mvp/frontend/x5.py prepare --out $P/prepare 2>&1 | tee $L/0_prepare.log
# 1. 冒烟：豆腐一个批次（记下用时）
date | tee $L/1_smoke.log
.venv/bin/python risk_mvp/frontend/soft48.py run --objects new_31 --seeds 7 --out $P 2>&1 | tee -a $L/1_smoke.log
date | tee -a $L/1_smoke.log
# 2. 全部 12 个，两路并行（已完成的批次会跳过）
.venv/bin/python risk_mvp/frontend/soft48.py run --objects bread_cinnamon_roll bread_braid bread_kaiser new_25 new_28 new_30 --out $P > $L/2_run_a.log 2>&1 &
.venv/bin/python risk_mvp/frontend/soft48.py run --objects new_31 new_32 bread_sesame_ring new_27 new_29 new_26 --out $P > $L/2_run_b.log 2>&1 &
wait
# 3. 合表
.venv/bin/python risk_mvp/frontend/soft48.py table --out $P 2>&1 | tee $L/3_table.log
cp $P/AG.txt $L/3_AG.txt
git status --porcelain | tee $L/3_git_after.txt
```

检查：每个批次的 `spec.json` 里材料应和 v9 一致（例如豆腐 E 27000、ν 0.45、τ 5.0）；`posecoder_plan.json` 里应有 `"flow": "rigid"` 和 `approach`。不满足时照常上传，但告诉用户。

#### 上传

```bash
P=outputs/risk_mvp
DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/frontend_AG
```

`share.sh` 默认不传 `grasp_*.npz`（不用加 `NPZ=1`）。上传成功后告诉用户"任务 2026-12-18-grasp-AG 已完成"。

#### 我会看什么

1. 12 个软物体按形变判的成功率（训练 8 / 测试 4），和任务 AF 里当刚体跑的结果（`own`：训练 40%、测试 9%）比。
2. 失败是压坏（d > τ）还是掉落、合拢前碰到；哪些物体 PoseCoder 选了两指捏而跑不了。
3. 每个物体的最大形变 d 和 τ 差多少：τ 除了 5 个借点心的，其余都是估计值。

---

## 已完成任务（记录，不要再执行）

### 2026-12-19-grasp-AN（已完成）

结果在 `tmp-grasp-results/frontend_AN/`（提交 9814917，源码 8983c25）。编码 agent 从 agent_AC 出发改了一轮（47 分钟，提前停；额度 46% → 49%）。越界检查通过：只改了 `policy.py`（+125 行），只用训练物体、种子 0 / 1、k = 8。

| 程序 / 力 | 训练 拿住 | 压坏 | 掉落 | 没抓到 | 测试 拿住 |
|---|---|---|---|---|---|
| agent_AC，k = 8 | 57% | 9% | 3% | 31% | 82% |
| 新程序，k = 8 | 67% | 10% | 18% | 5% | 76% |
| agent_AC，`fb`（任务 AL） | 43% | 6% | 16% | 35% | 76% |
| 新程序，`fb` | 44% | 9% | 39% | 8% | 69% |

- **撞桌基本解决**（没抓到 31% → 5%）：文具盒 8% → 50%，袋装饼干 4% → 38%，香蕉 0% → 17%。但这些多了的抓取在 `fb` 下大多掉了（文具盒、饼干 `fb` 下 0% / 4%，掉落 100% / 96%）。
- **测试变差**：灯泡 58% → 42%（k = 8），`fb` 下 46% → 21%。
- **单片薯片仍约 0%**：改成两指捏后不再撞桌，但 24 次里 13 次合拢时把薯片推走（合拢中被推动 20–50 mm），8 次压坏（阈值 0.2–6 N，2 N 的合拢力大多超过）。

### 2026-12-19-grasp-AL（已完成）

结果在 `tmp-grasp-results/frontend_AL/`（提交 7dfe20b，源码 94dacf5）。跑的是**手动乘倍数**版逐指防滑：某根手指摩擦利用率 > 0.55，当步把它和对面手指的力乘 1.3（乘在分力器结果上，不经过分力器），压坏概率超预算就不加。同 AK 设置（真值信念）。

| 做法 | 拿住 | 压坏 | 手指滑开 | 物体掉了 | 放弃 | 没抓到 |
|---|---|---|---|---|---|---|
| 训练 `fb` | 43% | 6% | 7% | 9% | 0% | 35% |
| 训练 `fb_slip` | 45% | 9% | 4% | 4% | 7% | 32% |
| 训练 `fb_finger`（手动乘） | 47% | 9% | 5% | 8% | 0% | 31% |
| 测试 `fb` | 76% | 0% | 3% | 21% | 0% | 0% |
| 测试 `fb_slip` | 75% | 0% | 1% | 7% | 17% | 0% |
| 测试 `fb_finger`（手动乘） | 75% | 0% | 6% | 19% | 0% | 0% |

- **薯片筒明显受益**：46% → 83%（手指滑开 42% → 0%）。文具盒 0% → 21%。
- **真掉没改善**：猕猴桃 46% → 42%，灯泡 46% → 54%，橘子 92% → 79%。
- **代价**：袋装饼干压坏 8% → 33%；拿住的抓取里 50%（训练）也加了力（误报）；39% 的抓取有加力被压坏预算挡住。
- 训练里掉落前加过力的 82 次，加力到掉落中位只有 2 步，来不及。
- 之后用户决定**所有的力都由分力器解**（任务 AM）。


### 2026-12-19-grasp-AK（已完成）

结果在 `tmp-grasp-results/frontend_AK/`（提交 9c8bbc5，源码 e8e6c60）。同 AJ（真值信念），改成每指一个区域、每指至少 0.3 N，并录了逐步信号（`signals.npz`）。

| 做法 | 拿住 | 压坏 | 掉落 | 放弃 | 没抓到 |
|---|---|---|---|---|---|
| 训练 `fb` | 44%（AJ 37%） | 6% | 16% | 0% | 34% |
| 训练 `fb_slip` | 45% | 9% | 8% | 7% | 31% |
| 测试 `fb` | 74%（AJ 65%） | 0% | 26% | 0% | 0% |
| 测试 `fb_slip` | 67% | 0% | 15% | 18% | 0% |

- **两处修正有效**：`fb` 训练 37% → 44%、测试 65% → 74%；苹果 67% → 83%，橘子 75% → 92%，猕猴桃 17% → 46%，海绵 0% → 88%（最小力）。
- **反射仍然没用**：训练 44% → 45%，测试 74% → 67%（变差）。
- **"掉落"里有一半其实没掉**：`fb` 训练 42 次里 25 次物体最后仍被举着（> 3.5 cm），只是有一根手指（多是食指）滑开了，按"施力手指全程接触"的标准算失败（薯片筒 11 次）。真正掉下来的：训练 17（猕猴桃 10），测试 14（灯泡 12）。
- **离线找信号（`fb`，拿住 179 次 vs 真掉 30 次）**：没有一个信号能提前分开。误报 10% 时，提前 5 步能抓到的：摩擦利用率 13%、物体在手里的转动速度 30%、转角 7%、位移 0%、力下降 7%。掉落发生在提起后第 9–97 步（中位 42）。
- **掉的时候力远低于压坏阈值**：灯泡掉时最大力约 2 N，阈值约 45 N（4%）；猕猴桃 3.1 N / 8.9 N。分力器只给"模型认为够"的最小力，而点接触模型没算进转动等因素。


### 2026-12-19-grasp-AJ（已完成）

结果在 `tmp-grasp-results/frontend_AJ/`（提交 581070c，源码 621f76f）。同任务 AI，信念换成真值（清单质量 + 压坏区间）。

| 做法 | 拿住 | 压坏 | 掉落 | 放弃 | 没抓到 |
|---|---|---|---|---|---|
| 训练 `fb`（真值） | 37% | 7% | 16% | 0% | 41% |
| 训练 `fb_slip`（真值） | 35% | 8% | 11% | 8% | 38% |
| 测试 `fb`（真值） | 65% | 0% | 35% | 0% | 0% |
| 测试 `fb_slip`（真值） | 67% | 0% | 17% | 17% | 0% |
| 对照：测试 `fb` / `fb_slip`（Astra，任务 AI） | 43% / 42% | 0% | 57% / 10% | 0% / 49% | 0% |

- **信念准了，不加反射就好很多**（测试 43% → 65%：漱口水瓶 67% → 96%，橘子 21% → 75%；训练里苹果 42% → 67%）。
- **反射仍然没用**：拿住训练 37% → 35%、测试 65% → 67%，掉落还是主要变成放弃。
- 找到三个问题（之前没发现）：
  1. **一个区域把三根手指的力加在一起**比单指的压坏阈值：信念只有一个区域时，分力器把三指力之和当作"区域力"，而仿真按单指判压坏，所以约保守 2–3 倍。苹果拇指 5.6 N 时分力器就认为到了 5%（单指实际约 0.2%）。放弃的抓取大多卡在 p = 0.05。
  2. **摩擦利用率分不开拿住和掉落**：不加反射时，拿住的中位数 0.50–0.52，掉落的 0.58；0.45 的阈值在 64–70% 的拿住抓取上也会触发。而且加力后利用率降不下来（薯片筒加了 12 次力，摩擦估计降到 0.51），说明切向力随捏紧一起变大，不是"力不够"。
  3. **轻物体分到的力接近 0 N**（海绵、空蛋糕纸托结束时拇指 0–0.06 N）：分力器没有最小力。
- 没抓到约 40%，仍是 PoseCoder 在扁平物体上碰桌面。


### 2026-12-18-grasp-AI（已完成）

结果在 `tmp-grasp-results/frontend_AI/`（提交 57203af，源码 60c3234）。15 个手机重建物体，训练 12 / 测试 3，每个 24 个摆放，判压坏；4 个会滚的物体转成了放稳姿态（之后都稳）。软体按刚体仿真，和刚体一起报。

| 做法 | 拿住 | 压坏 | 掉落 | 安全放弃 | 没抓到 |
|---|---|---|---|---|---|
| 训练 `fb` | 35% | 9% | 16% | 0% | 40% |
| 训练 `fb_slip` | 34% | 9% | 6% | 14% | 38% |
| 测试 `fb` | 43% | 0% | 57% | 0% | 0% |
| 测试 `fb_slip` | 42% | 0% | 10% | 49% | 0% |

- **拿住没有变多**：反射把掉落几乎都变成了"安全放弃"。
- **加不上力的原因是 Astra 的易碎度估计太悲观**：真实压坏区间比 Astra 给的安全范围高 3–10 倍（苹果 12–50 N vs 3.1–8.2 N，橘子 8–32 vs 3.6–9.8，猕猴桃 5–20 vs 1.9–4.7，软捏捏 30–90 vs 3.5–13.9）。苹果、香蕉、猕猴桃、咖啡盒、饼干、小面包的第一次分配就已超出 5% 预算（压坏概率界 0.6–0.99），漱口水瓶、灯泡正好卡在 5%，所以反射一要加力就被预算拒绝（训练 100 次放弃全部有被拒的加力）。质量也常估低：橘子 87 vs 135 g，文具盒 62 vs 116 g，猕猴桃 66 vs 108 g。
- **检测很早，但误报多**：测试集首次触发中位数在提起后 8 步，比掉落早约 60 步；但拿住的抓取里训练 48/98、测试 28/30 也触发了，其中训练 37、测试 21 次会被判"放弃"。真机上真的放下的话，拿住率会掉到约 21% / 13%。
- **没抓到 40% 是 PoseCoder 在新物体上的问题**：扁平物体手碰到桌面（香蕉 15、饼干 15、单片薯片 18、文具盒 21–23、海绵 21 次 `table`）。
- 真正压坏的主要是空蛋糕纸托（15/24）和袋装饼干（8/24）。


### 2026-12-19-grasp-AH（已完成）

结果在 `tmp-grasp-results/frontend_AH/`（源码提交 774dbd0，无报错，57 个测试通过；日志里 Genesis 退出时的 `save_current_context` 报错不影响结果）。当前 PoseCoder（agent_AC），程序自己的力（2 / 1 / 1 N），v8 压坏阈值，观测换成前、左两路相机的深度（不用分割模型）：

| 物体 | 深度观测中心误差（平均 / 最大） | 拿住（深度） | 拿住（真实凸包，任务 AF） |
|---|---|---|---|
| 网球（24 次） | 2.3 / 2.8 mm | 96% | 100% |
| 泡沫块（24） | 0.9 / 1.6 mm | 100% | 100% |
| 柠檬（24） | 2.5 / 4.3 mm | 100% | 100% |
| 纸筒（24） | 0.5 / 0.5 mm | 100% | 100% |
| 马克杯（测试，48） | 5.1 / 12.6 mm | 96% | 100% |
| 薄纸盒（测试，48） | 0.6 / 1.9 mm | 98% | 98% |

- 训练 4 个 99%（96 次），测试 2 个 97%（96 次）：换成深度后几乎不掉。马克杯误差最大（把手让外壳偏一侧），掉了 2 次（抬起时滑落）。
- 链路冒烟通过：网球的仿真深度存成真机格式 → `depth_obs.py real` 出计划（2986 个物体点，高 66 mm）→ `real_traj.py` 回放 `status ok`，拿住，各项检查都过；最快的一段机械臂 0.5 rad/s。
- 冒烟发现流程在下降和合拢之间有 `correct` 段（机械臂微调），执行器原来漏了这段，已修（提交见 git log）。

### 2026-12-17-grasp-AF（已完成）

结果在 `tmp-grasp-results/frontend_AF/`（源码提交 593c8f8，2026-12-14 14:17 → 14:59，无报错；4 次运行都读到 48 个物体的 v8 压坏范围，也都判了压坏）。当前 PoseCoder（agent_AC），成功 = 拿住且没压坏：

| 力 | 训练 32（768 次） | 测试 16（768 次） |
|---|---|---|
| `own`：程序自己的力（2 / 1 / 1 N） | 44%（压坏 3%，掉落 37%，没抓到 16%） | 35%（压坏 5%，掉落 46%，没抓到 13%） |
| `k8`：按真实质量和摩擦给足（k = 8） | 68%（压坏 7%，掉落 14%） | 50%（压坏 10%，掉落 30%） |
| 对照：任务 AC，k = 8 不判压坏 | 74% | 54% |

- **2 / 1 / 1 N 主要是托不住**：重的物体几乎全掉，包括苹果、橙子、罐头、木块（0%），茶杯 38%，鹅蛋 12%，梨、彩椒、茄子（0%）。它压坏的是最脆的几个：脆筒 22 次、薄塑料杯 15 次、果冻 10 次、纸杯 8 次、豆腐 6 次。
- **k = 8 托得住，但会压坏又重又脆的**：豆腐 24/24 次压坏（251 g，阈值 0.5–8 N），果冻 18/24，脆筒 22/48，杯子蛋糕 18/48，薄塑料杯 15/48，纸杯 8/24，茄子 8/48，彩椒 7/48。
- **结论**：两种力都不看易碎度，一个掉一个坏。按物体估"多大力会坏"（ForceBelief）有空间：测试集上 k = 8 有 10% 压坏，2 / 1 / 1 N 有 46% 掉落。v8 阈值下，压坏只让 k = 8 少了 4–6 个百分点，主要失败仍是抓不到和掉落。


### 2026-12-16-grasp-AE（已完成）

结果在 `tmp-grasp-results/frontend_AE/`（源码提交 7656e5b，2026-12-14 01:11 → 05:01，无报错；软面包的 spec 都写着 `"flow": "rigid"`）。老划分 17 个物体，实例和主表相同，每种做法 672 次抓取：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 → 6 次 | 刚体 11 | 软面包 6 |
|---|---|---|---|---|---|---|
| A. Astra 全包（Astra 选抓法 + Astra 定力） | 30% | 13% | 56%（含 14% 没有抓法） | 30% → 30% | 37% | 5% |
| B. PoseCoder + Astra 定力 | 54% | 13% | 33% | 54% → 54% | 69% | 0% |
| 对照：PoseCoder + 固定力 / + ForceBelief（+ 更新） | 20% / 77% | 28% / 3% | 52% / 20% | | 24% / 76% | 6% / 82% |

- **Astra 给软面包的力太小**：6 个面包都给 0.1–1.5 N 左右，拇指只有 0.3–0.4 N，B 全掉；A 只有 pastry003 拿住 7 次。
- **刚体上 Astra 的力有对有错**：
  - 太大：柠檬拇指约 5 N，全部压坏。
  - 太小：鹅蛋全掉；草莓、李子、桃部分压坏或掉落。
  - 正好：茶杯、汤罐都是 100%，ForceBelief 在这两个物体上 0%（全掉）。
- **A 的抓法**：
  - 玻璃杯、汤罐 Astra 前 3 个选择都没让三指碰到，按全失败计。
  - 草莓 0%（B 75%），泡沫砖 42%（B 92%）。
  - A 的实例质量随抓法变化，和主表实例不完全相同。


### 2026-12-14-grasp-AC（已完成）

结果在 `tmp-grasp-results/frontend_AC/`（源码提交 2e025fb，2026-12-13 22:02 → 12-14 01:01，无报错）。kin.py 加了"抓得稳不稳"的打分（quality），编码 agent（gpt-6-astra / medium，用时 1 小时 52 分，额度 14% → 19%）再改一轮 PoseCoder。

- **打分有没有用**（基线 AA 的 622 次首抓）：同一物体内 AUC `eps` 0.68、`lift_ratio` 0.64，有一些区分力；`opposition` 0.54、两项高度分数 ≈ 0.5，没用。
- **越界检查通过**：只改了 `policy.py`（+223 行），k 一直是 8，只用种子 0/1，没跑留出物体（日志里的 `docs/dataset_48_*` 只是 git status 列出的未跟踪文件，没有读取）。
- **改了什么**：只在首抓、而且 `eps < 0.027` 且 `lift_ratio < 0.279` 时，在原计划周围试 7 个平移（±10 mm），分数明显更好才换。扁平和近圆中高的形状不动。8 轮里只有这一版在两个种子上都超过 AA，每个种子多拿住 2 次（+0.26 个百分点）。
- **评价（种子 7，k = 8）**：

| 划分 | agent_AA | 新程序 |
|---|---|---|
| 训练 32 | 73% | 74% |
| 测试 16 | 51% | 54% |
| 其中老划分测试物体 | 69% | 69% |

- 测试物体的提升几乎都来自橡胶鸭（2% → 27%），彩椒、梨各 +4 至 +5 个百分点。最大退步是冰淇淋脆筒 73% → 67%，在 15 个百分点的线以内：**按标准通过**。
- **掉落诊断**（AB 的 9 个训练物体，首抓）：拿住 81 → 88 次（木块 9 → 12），掉落原因的分布没有变。
- **结论**：quality 只带来很小的提升，训练集上几乎没变；测试集 +3 个百分点主要靠一个物体，只有一个种子。

### 2026-12-15-grasp-AD（已完成）

结果在 `tmp-grasp-results/frontend_AD`（commit 9c40c8c）。检查通过：拿住时向上合力 / 重量中位数 1.00。报告的"掉了"一节只算了保持时掉的 20 次，漏了合拢、抬起时掉的，脚本已修好，云端用 `load.json` 补算。

- 拿住的抓取（511 次），保持阶段：施力的三根指尖占接触力 97%、托住重量 93%；无名指小指 2% / 7%；手指中段 2% / 0%；手掌 0%。
- 无名指小指托重量多的只有几个物体：罐头 81%、辫子面包 43%、笔筒 32%、草莓 31%。木块、豆腐、纸杯合拢时主要靠手指中段。
- 掉了的抓取（96 次）合拢结束时和拿住的分布一样（指尖约 90–100%），力落在哪里解释不了掉落。

### 2026-12-14-grasp-AB（已完成）

结果在 `tmp-grasp-results/frontend_AB`（commit 554f71a）。报告那一步因为脚本没建输出文件夹而报错，报告在云端补出；报告里的接触高度算错了，已修好（commit 6501ed1）。

- 力加到 2 倍、4 倍（k = 16、32）基本没用，有的更差。训练物体（第一次尝试，24 次）：餐盒 0/0/0，凯撒面包 1/2/2，番茄 5/5/5，猕猴桃 20/20/4，木块 12/1/2，文具盒 17/20/9。
- 测试物体：只有橡胶鸭（2% → 10% → 25%）和薄塑料杯（6% → 6% → 33%）加力有用；彩椒、杯子蛋糕变差。
- 掉的原因是手指位置和方向：餐盒食指、中指碰在上沿、和拇指不相对；凯撒面包、番茄掉的抓法相对程度更低（0.79 / 0.61，拿住的 0.87 / 0.83）。
- 面包、木块、毛绒兔拿住时指尖几乎不受力，是包裹兜住的。

### 2026-12-13-grasp-AA（已完成）

结果在 `tmp-grasp-results/frontend_AA`（commit bb131f5）。

- 编码 agent 用了约 85 分钟，提前停下。只改了 `policy.py`，没跑测试物体。
- 拿住率（上一版 agent_Z → AA）：训练物体（种子 7）71% → 74%，测试物体 50% → 51%。
- 变化大的：文具盒 0% → 71%，肉桂卷 4% → 38%，洗护瓶 54% → 71%；餐盒仍 0%。
- 自由手指只在餐盒、文具盒、苹果、橙子、番茄上用；测试物体里只有杯子蛋糕用到。
- `kin.py`：手指位置和仿真一致；"手指提前碰到物体"判得全对；撞桌、没碰到大多漏报。

### 2026-12-12-grasp-Z（已完成）

结果在 `tmp-grasp-results/frontend_Z/`（`table/table.md.txt`）、`dev/`、`aperture/`。

- **模型**：astra-6.3 用 ChatGPT 账户的 Codex 不支持（`model_not_found`），模型检查失败。执行方说用户同意改用 Astra，按账户的模型列表在本地把 `astra_model.py` 改成 `gpt-6-astra`（推理强度 medium），编码 agent 用的就是它（日志第一行确认）。这个改动没有推到 main。Codex 用了约 73 分钟（限 150），账户周额度 2% → 5%。
- 越界检查通过：除了上面那处模型设置，只改了 `policy.py`（+90 行），没有跑留出物体，k 一直是 8。基线 agent_Y 默认种子 62.4%，和任务 Y 一致（aperture = 0 时动作执行没变）。
- 张开幅度：指尖距离从 aperture 0 到 1 只增加约 23 mm（拇指—食指 149 → 172 mm，量的是指尖连杆原点）。

| 拿住率（k = 8） | agent_Y | agent（任务 Z） |
|---|---|---|
| 训练 · 老 12 个（288） | 79% | 78% |
| 训练 · 新 20 个（480） | 51% | 66% |
| 测试 · 老 4 个（192） | 66% | 69% |
| 测试 · 新 12 个（576） | 31% | 44% |
| 测试 · 合计（768） | 39% | 50% |

- 按判断标准通过：测试合计 +11 个百分点，没有一个测试物体掉超过 15 个百分点（最多：薄塑料杯 10 → 4%）。
- aperture 只用在一条规则上：宽（窄向宽度 > 90 mm）且不扁的物体张开 0.5，训练里覆盖花盆、笔筒（都从 0 到 100%）；测试里触发在马克杯（0 → 100%）和薄塑料杯（没用）。
- 其余提升来自高细物体的向内偏移等调整：木块 8 → 79%、洗护瓶 54 → 71%、毛绒兔 25 → 42%；测试里冰淇淋脆筒 6 → 73%、灯泡 85 → 98%。
- 还没解决：餐盒、文具盒（扁且宽，手先碰到）、香蕉、蛋卷、面包撞桌；测试里的软物体（橡胶鸭、沐浴海绵、杯子蛋糕、茄子）、芝麻圈、薄塑料杯。

### 2026-12-12-grasp-Y（已完成）

结果在 `tmp-grasp-results/frontend_Y/`（`table/table.md.txt`）、`dev/`（agent 的每一轮）。Codex 用了约 98 分钟（限 150），账户周额度 0% → 1%。越界检查通过：只改了 `policy.py`（+65 行），没有跑留出物体，k 一直是 8。Codex 用 grep 看过 `harness.py`，输出里有旧划分的留出名单（李子、灯泡、鹅蛋、Semmel），没有碰新的测试物体。

力系数 k = 8（X4、X5 是 4），三个程序：

| 拿住率 | 模板 | agent_G | agent（任务 Y） |
|---|---|---|---|
| 训练 · 老 12 个（288） | 40% | 78% | 77% |
| 训练 · 新 20 个（480） | 18% | 39% | 52% |
| 测试 · 老 4 个（192） | 34% | 66% | 66% |
| 测试 · 新 12 个（576） | 14% | 26% | 31% |
| 测试 · 合计（768） | 19% | 36% | 40% |

- 按判断标准通过：测试合计 agent 比 agent_G 高 4 个百分点，老 4 个测试物体一个没变（李子 98、灯泡 85、鹅蛋 79、芝麻圈 0%）。
- k = 4 → 8，agent_G 本身就涨了很多（新训练物体 28 → 39%，新测试物体 16 → 26%）：橙子、猕猴桃、梨、彩椒、汤罐、果冻、机器人玩具、横放鹅蛋上 X5 的"提起时掉"大多是力不够。
- agent 只改了一处主要规则：扁的物体（高 / 窄宽 < 0.8）用 −45° 包裹、向内 15 mm（原来 −30°、10 mm），再加上撞桌、没碰到之后的重试（抬高、向内移）。扁规则覆盖 10 个训练物体（三个面包、香蕉、餐盒、金枪鱼罐头、文具盒、海绵、果冻、豆腐）。
- 训练上的收益：空塑料瓶 0 → 100%、金枪鱼罐头 4 → 100%、厨房海绵 12 → 62%、果冻 83 → 100%；变差的有凯撒面包 12 → 4%（撞桌）、肉桂卷 4 → 0%。
- 测试上的收益几乎都来自小食品盒（0 → 60%，扁规则用到了没见过的扁盒子上），薄塑料杯 0 → 6%；其他测试物体和 agent_G 一样。
- 还没解决的：宽的物体（餐盒、花盆、文具盒、笔筒、马克杯：手先碰到或提起时脱开）、香蕉、蛋卷（会倒）、芝麻圈（太扁）；测试里的软物体换成刚体后很滑（橡胶鸭、沐浴海绵、杯子蛋糕、茄子大多提起时掉）。agent 试过按宽度抬高手腕、宽物体改用包裹，都没用，已舍弃。

### 2026-12-11-grasp-X5（已完成）

结果在 `tmp-grasp-results/stereo_X5/`（`report.json` 有每个物体）。32 个新物体尺寸全部对上；番茄（倾斜 25°）、茄子（19°）、粗蛋卷（71°，立着会倒）放在桌上不稳。定位全部成功（not_located 为空）。

| | 物体 | 摆放 | 特权中心 | 相机定位 |
|---|---|---|---|---|
| 训练 | 老 16 中的 12 个 | 288 | 75% | 74% |
| 训练 | 新 20 个 | 480 | 28% | 28% |
| 测试 | 老 4 个 | 192 | 59% | 59% |
| 测试 | 新 12 个 | 576 | 16% | 16% |

- 相机定位和特权中心几乎每个物体都一样：定位不是问题。定位误差大的是香蕉 22 mm、茄子 24 mm（又扁又长）、文具盒 11 mm、马克杯 11 mm（把手）、木块 10 mm，但抓取结果也没差。
- 老物体和 X4 一致（训练 74–75%；李子、灯泡、鹅蛋相同），新物体接入没有影响老物体。
- PoseCoder（agent_G，只在老 12 个训练物体上调过）在新物体上基本不行。失败方式：
  - 手还没合拢就先碰到物体（pre_touch，几乎 100%）：空塑料瓶（20 cm 高）、餐盒（15 cm 宽）、花盆、笔筒、文具盒、薄塑料杯、马克杯，都是大或宽的物体。
  - 手指碰不到（never_touched）：香蕉（37 mm 高）、粗蛋卷（倒下）、芝麻面包圈（21 mm）。
  - 抬起时掉（lost_lift）：金枪鱼罐头、小食品盒（30–34 mm 扁）、面包、海绵、橡胶鸭、茄子；合拢时掉（lost_close）：木块（450 g）、冰淇淋脆筒。
  - 抓得好的新物体：纸筒、薄纸盒、豆腐 100%，解压球 96%，苹果 88%。
- 评审文件里老水果的质量比现在仿真用的大很多（草莓 43 vs 18 g、桃 117 vs 33 g、柠檬 95 vs 29 g、李子 62.5 vs 25 g）；这次老物体仍用原质量。

### 2026-12-11-grasp-X4（已完成）

结果在 `tmp-grasp-results/stereo_X4/`。新内参下先重跑 X3-H：hull_z 平均 2.9 mm、82% ≤ 5 mm，相机位姿检查 1e-7，手没碰桌子。然后 PoseCoder（agent_G，不改）用 H 两张图算出的中心去抓，对照组是特权观测，同样的摆放：

| | 摆放 | 特权观测 | 相机定位 |
|---|---|---|---|
| 训练物体 | 288 | 74% | 74% |
| 留出物体 | 192 | 64% | 62% |

- 每个摆放逐一对比：训练 288 个里 285 个结果完全相同，3 个变了（都在辫子面包，2 个变好 1 个变坏）；留出 192 个里 9 个变了（3 个变好 6 个变坏，鹅蛋、Semmel、灯泡），留出物体的定位误差都不大（0.6–3.9 mm），所以这几个变化更像仿真本身的随机差异，不是定位造成的。
- 定位误差最大的茶杯（平均 8.2 mm）和汤罐（5.2 mm）抓取结果和特权组一个不差。
- 结论：用相机定位代替特权中心，抓取成功率不掉。
- 特权组训练物体 74%，比任务 G 记录的 78% 低 4 个点（288 个摆放，约 1.6 个标准误）；两组在同一次运行里对比，不影响上面的结论。

### 2026-12-11-grasp-X3（已完成）

结果在 `tmp-grasp-results/stereo_X3_H/`、`stereo_X3_J/`。新算法 `hull_z`（水平用掩码中心三角化，高度取雕出形状的中间）：

- **H**（40 cm 正上方 + 30 cm 侧面低处 5°）：平均 2.9 mm，≤ 5 mm 81%，和离线预测一致（2.8 mm、84%）。雕出的高度误差 3.0 mm。手没碰桌子、没碰物体，物体没动。不合格的只有三个杯子和汤罐（水平偏 4–8 mm；茶杯的“真实中心”含把手）。
- **J**：低处那个位置 136 / 136 次手碰到桌子，作废；平均 6.1 mm，41%。

### 2026-12-11-grasp-X2（已完成）

结果在 `tmp-grasp-results/stereo_X2/`，数字和 X 完全相同，多存了掩码、相机参数和凸包，供云端离线试拍照位置。

### 2026-12-11-grasp-X（已完成）

结果在 `tmp-grasp-results/stereo_X/`（提交 633c30b），136 / 136 条，约 2 分钟。腕部相机两张图、仿真分割掩码中心三角化：

- 误差平均 7.2 mm，≤ 5 mm 的 49%。水平平均 1.9 mm（91% ≤ 5 mm），高度有系统偏差：高物体偏高（玻璃杯 +20、灯泡 +15、纸杯 +13、汤罐 +10 mm），扁面包偏低（−5 到 −12 mm）。
- 相机约定正确（位姿核对 5.6e-8，柠檬 0.7 mm）。

### 2026-12-10-grasp-W4（已完成）

结果在 `tmp-grasp-results/soft_W4/`（提交 953111e），432 / 432 条记录，各轮 spec 都是 `"flow": "rigid"`，任务 Q 模型未变。

- 成功（压坏 / 掉落）：fixed 6%（0 / 94%）；HandPrior + 更新 79%（0 / 21%）；ForceBelief + 更新 82%（0 / 18%）。
- 第 1 次成功：HandPrior 29%，ForceBelief 46%（起点拇指 3.6 vs 4.7 N）；两者第 2–4 次都加到 8 N 上限。
- 从没压坏（d 最大 1.53%）。剩下的失败都是 pastry002、010 在 8 N 下只提起 23–35 mm。

### 2026-12-10-grasp-W3（已完成）

结果在 `tmp-grasp-results/soft_W3/`（提交 7dd73d3），两路并行约 16 分钟。抓取流程改成和刚体一样（先从 12 cm 上方下降；无名指、小指等三指碰到后再合拢），设置同 W1b：

- 拿住 14 / 24（W1b 5 / 24），压坏 0，d 最大 1.29%。
- 每个面包能拿住的力（食指 / 中指）：001 3–4 N；002 4 N；003 1–4 N；005 2–4 N；010 3–4 N；011 3–4 N。

### 2026-12-10-grasp-W2（已完成）

结果在 `tmp-grasp-results/soft_W1b/`、`soft_W2/`（提交 cfcf457），两路并行约 2.5 小时。`labels.json` 里没有 pastry 的回答，HandPrior 用的是总体先验（中位数 7 N）。

- W1b（修正位姿后重跑 W1，食指 / 中指 1–4 N）：24 次中拿住 5 次，只有 pastry003（2–4 N）和 pastry005（3–4 N）；001、002、010、011 在任何力下三指都没一起拿住，录像里手偏高、手指在面包上方合拢。
- W2（432 次抓取，判坏 d > τ）：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 → 6 次 | 拇指力第 1 → 6 次 |
|---|---|---|---|---|---|
| 固定力（拇指 2 N） | 0% | 0% | 100% | 0% → 0% | 2.0 → 2.0 N |
| HandPrior + 更新 | 32% | 0% | 68% | 4% → 42% | 3.6 → 6.7 N |
| ForceBelief + 更新 | 31% | 0% | 69% | 12% → 38% | 4.7 → 7.1 N |

- 一次都没压坏（d 最大 1.78%）。成功只来自 pastry003、005（83–96%）和部分 pastry011；001、002、010 全掉，是抓法问题。

### 2026-12-09-grasp-W1（已完成，结果作废）

**作废**：`soft_e2e.py` 把 `soft_grasp.py` 默认的网球偏移（−15 / +5 / −7.5 mm）加到了 PoseCoder 的位姿上，手没放在 PoseCoder 规划的位置。已修复，任务 W2 第 1 步重跑。以下是作废前的记录。

结果在 `tmp-grasp-results/soft_W1/`（提交 6166621）。PoseCoder 抓法（6 个面包都选 wrap）放到 SoftVTBench 的 6 个 FEM 面包上，食指 / 中指 1–4 N（拇指 2 倍），按 SoftVTBench 的 d > τ 判坏：

- 24 次抓取：成功 13、捏坏 0、掉落 11。
- d_max 只有 0.35–1.76%，τ 是 7.1–10.7%，R_max ≤ 0.19：4 N 也远捏不坏。
- 能拿起来的力：001 2–4 N；003 1–4 N；005 2–4 N；010 3–4 N；011 3 N。002（熊猫面包，最大）任何力都没拿住：手掌压在面包上面，手指从顶上滑过。
- 每个面包只有一个位姿、一个种子。

### 2026-12-09-grasp-V（已完成）

结果在 `tmp-grasp-results/frontend_V/`（提交 4831faf）。固定模板抓取 + 不接 B（2 / 1 / 1 N），流程同任务 N：

- 和其他行同样的 11 个物体（不含纸杯），抓不到的按 0% 计：成功 10%、压坏 40%、掉落 32%、抓不到 18%（玻璃杯、汤罐 8 个摆放都没有三指同时碰到）；第 1 次 → 第 6 次 10% → 9%。对照模块 A 抓法 + 不接 B 24%。
- 茶杯固定模板 56%（模块 A 0%）；纸杯固定模板能碰到但 100% 压坏。
- 抓法不同，实例质量随抓法能托住的重量变化，与其他行实例不完全相同。

### 2026-12-09-grasp-U（已完成）

结果在 `tmp-grasp-results/frontend_U/`（提交 d398d2b）。修复接线后重跑 CensorBayes（设置和实例同 P / Q / R）：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 |
|---|---|---|---|---|
| CensorBayes（任务 Q 模型），不更新 | 76% | 3% | 20% | 76% → 77% |
| CensorBayes（任务 Q 模型）+ 更新 | 76% | 4% | 21% | 76% → 76% |
| 改起点（任务 S 模型），不更新 | 69% | 4% | 27% | 70% → 68% |
| 改起点（任务 S 模型）+ 更新 | 76% | 4% | 20% | 70% → 78% |
| 对照：手写不更新 / 手写 + 更新 | 68% / 76% | 3% / 4% | 29% / 21% | 69% → 68% / 68% → 75% |

- CensorBayes 第 1 次抓就 76%（手写先验 69%），主要来自泡沫砖（100%，手写第 1 次 12%）和柠檬（88%，手写 79%）；草莓更差（不更新 77%、更新 62%，手写 88% / 79%）。泡沫砖不在训练数据里。更新对它没有额外提升。只有一个种子。
- 改起点后基本等于手写方案，没有提升。
- 分力器求解成功比例：柠檬 0.79（+ 更新）、泡沫砖 1.0，修复生效；改起点模型不更新时泡沫砖仍 0.06（它和手写先验一样把泡沫砖估得太脆）。

### 2026-12-09-grasp-T（已完成）

结果在 `tmp-grasp-results/frontend_T/`（提交 3a1ae05）。导出 11 个物体 × 8 个实例第 1 次抓取的真实卡片与信念：

- 模型在真实卡片上**并不**把柠檬、泡沫砖、桃估得很脆（任务 S 模型的 5% 力上限都高于手写规则）；接触读数换成训练平均值，估计变化不到 1%。
- 云端据此找到真正原因：**接线错误**（`e2e.py` 把 CensorBayes 的风险曲线直接交给分力器）。分力器把曲线读成各段直线的最大值，只对凸曲线成立；CensorBayes 的曲线不凸，远处饱和的平线被延伸到小力处，分力器读到的压坏风险约 12–20（柠檬 2 N 处实际 0.2–0.8），几乎每步无解、退回“先拿住”。任务 Q、R、S 的 CensorBayes 结果因此作废。
- 修复：交给分力器前按 `bayes_prior.hazard` 的做法改成凸曲线（只会更谨慎）；加测试（49 个通过）。

### 2026-12-09-grasp-S（已完成）

结果在 `tmp-grasp-results/frontend_S/`（提交 e5e940b）。CensorBayes 改起点（在手写先验上修正，5 成员 × 6000 步），连抓设置同 P / Q / R：

- **作废（见任务 T：接线错误）。** `censorbayes`（+ 更新）68%、压坏 11%、掉落 22%；`censorbayes_prior`（不更新）67%、11%、22%。和任务 Q 的模型**逐次结果完全相同**（528/528），手写 + 更新仍是 76%。
- 原因（云端检查 episodes）：两个 CensorBayes 模型在柠檬、泡沫砖、桃等物体上分力器几乎每步都无解（求解成功比例 6%；手写 + 更新在柠檬上 76%、泡沫砖 84%），无解时退回"先拿住"，用力与风险值无关，所以起点改了也看不出差别。
- 用手工设定的卡片测新模型，它的估计接近手写规则（柠檬 3.6 N，手写 4.05 N），分力器应该有解；说明真实卡片（Astra 标签、理由、接触读数）上网络给出了很低的估计。真实卡片在 5090 上，云端看不到。

### 2026-12-08-grasp-R（已完成）

结果在 `tmp-grasp-results/frontend_R/`（提交 de65930）。补跑两种做法，设置和实例同 P / Q：

- `censorbayes_prior`（CensorBayes，不更新）：成功 67%、压坏 11%、掉落 22%（更新后 68%：更新几乎不起作用）。
- `oracle`（真实阈值，力 ≤ 阈值 − 0.25 N）：70%、7%、23%，低于手写 + 更新（76%）。草莓 8%（压坏 50%、掉落 42%）：弱点阈值低于拿住所需的力，硬上限无法满足，分力器放弃上限。不算草莓：oracle 76%、手写 + 更新 75%。李子三种带 B 的做法都是 75%。

### 2026-12-08-grasp-Q / Q2（已完成）

结果在 `tmp-grasp-results/frontend_Q/`（提交 cbfa511）。Q 训练 CensorBayes（5 成员 × 6000 步，无试探，2212 个训练样本）；Q 的连抓因设备不一致报错，Q2 修复后重跑。设置同任务 P：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 |
|---|---|---|---|---|
| equal（消融） | 69% | 12% | 18% | 69% → 69% |
| bayes（手写先验 + 更新） | 76% | 4% | 21% | 67% → 75% |
| censorbayes（风险模型 + 更新） | 68% | 11% | 22% | 67% → 68% |

- 风险模型没有赢手写先验。它学到的先验基本是组平均（局部损坏组中位数 1.5 N），几乎不用 Astra 的区域标签：草莓上不知道弱点在哪，压坏 54%（手写 15%）；柠檬（实际 2–5 N）被估得太脆，分力器满足不了 5% 预算，退回"先拿住"，结果和 equal 完全相同（62%，压坏 38%）。
- 更新部分本身正常（离线检查：一次压坏后该区域的压坏概率按预期上升），但力已经降不下去（再低就掉），所以按次数基本不涨。

> 注意：任务 N、O、P 里的"模块 B"（prior / bayes）是简化版：先验用手写公式，没有接风险模型 CensorBayes 和轻捏试探。接入 CensorBayes 见任务 Q。

### 2026-12-08-grasp-P（已完成）

结果在 `tmp-grasp-results/frontend_P/`（提交 97b40d7）。和任务 O 相同，只把玻璃杯调到 10–30 N、茶杯 15–40 N（只在这次运行里覆盖）：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 |
|---|---|---|---|---|
| fixed | 24% | 36% | 40% | 24% → 25% |
| equal（消融：无压坏约束） | 69% | 12% | 18% | 69% → 69% |
| tactile（消融：无压坏约束） | 67% | 11% | 22% | 67% → 67% |
| prior（模块 B，不更新） | 68% | 3% | 29% | 69% → 68% |
| bayes（模块 B + 贝叶斯） | 76% | 4% | 21% | 68% → 75%（第 4、5 次 78%） |

- 玻璃杯所有做法都不再压坏（bayes 47/48，其余 48/48）；茶杯仍全掉（模块 A 的抓法）。
- prior 和消融打平：压坏 3% 对 12%，但掉落 29% 对 18%（泡沫砖先验估得太脆，92% 掉）。bayes 比 equal 高 6 个百分点、比 tactile 高 9 个。

### 2026-12-08-grasp-O（已完成）

结果在 `tmp-grasp-results/frontend_O/`（提交 efedb41）。任务 N 的快照，11 个物体 × 8 个实例 × 6 次，五种做法同一次运行：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 |
|---|---|---|---|---|
| fixed | 20% | 41% | 39% | 19% → 18% |
| equal（防滑，不管易碎度） | 60% | 22% | 18% | 60% → 60% |
| tactile（类 TacDexGrasp） | 58% | 20% | 22% | 58% → 58% |
| prior（模块 B，不更新） | 59% | 12% | 29% | 59% → 59% |
| bayes（模块 B + 贝叶斯） | 69% | 10% | 21% | 58% → 73% |

- 只用 Astra 先验时，考虑易碎度和不考虑打平：压坏少一半（12% 对 22%），掉落多（29% 对 18%）。草莓 88% 对 38% / 0%、柠檬 77% 对 62%；但泡沫砖先验估得太脆，6% 对 100%。
- 加贝叶斯更新后赢所有对手：69% 对 60%；第 1 次和 prior 一样（58%），第 2 次起拉开。
- 玻璃杯：除 bayes（23%，最后一次 50%）外所有防滑做法 100% 压坏；茶杯、汤罐所有做法都拿不住（模块 A 的抓法）。

### 2026-12-08-grasp-N（已完成）

结果在 `tmp-grasp-results/frontend_N/`（提交 bedbb0e）。纸杯没有摆放三指都碰到，跳过；其余 11 个物体 × 8 个实例 × 6 次。

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次成功 |
|---|---|---|---|---|
| fixed（不接 B） | 19% | 41% | 40% | 18% → 18% |
| prior（接 B，不更新） | 59% | 12% | 28% | 59% → 59% |
| bayes（接 B + 贝叶斯更新） | 69% | 10% | 21% | 58% → 70%（第 4、5 次 74%） |

- 模块 B 有用：草莓、桃、李子、灯泡，固定 2 N 压坏，B 用 0.4–0.6 N 拿住；网球、鹅蛋固定力掉，B 用约 5 N 拿住。
- 贝叶斯更新有用：玻璃杯先验估得太结实（7.5 N 全压坏），更新后降到约 2.5 N，第 4 次起成功 4/8；泡沫砖先验估得太脆（掉），第 2 次起 8/8。
- 三种做法都 100% 掉的：茶杯、汤罐。模块 A 选的抓法本身拿不住（汤罐在模块 A 自己的力下也是提起时掉），不是模块 B 的问题。

### 2026-12-08-grasp-L（已完成）

结果在 `tmp-grasp-results/frontend_L/`（提交 ded6d6f）。闭环按单指摩擦利用率加力（`moduleB_grip`），同样 12 个物体上拿住 / 压坏 / 掉落：

- 固定力 13% / 50% / 25%；开环 B + Astra 41% / 26% / 22%；按位移闭环 + Astra 48% / 38% / 6%；**按摩擦利用率闭环 + Astra 58% / 28% / 6%**；
- 真值输入：开环 B 57% / 0% / 28%；按摩擦利用率闭环 49% / 19% / 19%。
- 问题：闭环只加力不降力，很多本来拿得住的摆放也被加力；这偏离了最初"损坏概率 ≤ 5%"的设计。之后的 `GripLoop2`（提交 fbf9266）没有作为任务执行，暂停。
- 用户决定：先停掉这些代替品，把模块 A 和真正的模块 B 接起来（任务 N）。

### 2026-12-08-grasp-K（已完成）

结果在 `tmp-grasp-results/frontend_K/`。开环模块 B 加逐步记录，结果和任务 I 几乎一致（960 个摆放中 3 个不同）。滑动检测器的离线校准（`calib/`）：

- **物体在手里的位移、速度、转动都区分不了滑落**：误报率 ≤ 10% 时，这几类检测器的抓到率最高 0%。原因是拿住的物体在手里也会转、会下沉几毫米，汤罐拿住时转约 30°。
- **摩擦利用率（施力手指中切向力 / 法向力的最大值）能区分**：误报 7% 时抓到 47%（> 0.7，1 步）。不算面包时，提起后前 10 步里拿住的约 0.2–0.4，松脱的约 0.5–0.7。
- **松脱发生在提起开始后 7–29 步**（中位数 14 步），能提前报警的时间只有几步。所以改用"按摩擦利用率连续调节夹持力"，不用阈值报警（任务 L）。
- 范围调整：之后先在三组不变形的物体上验证，面包改用 FEM 软体加 SoftVTBench 的形变判定。

### 2026-12-07-grasp-J（已完成）

结果在 `tmp-grasp-results/frontend_J/`。闭环：提起和保持时物体相对手腕的速度（3 个控制步）> 3 mm/s 就把力 ×1.05，上限为信念中位数。

| 拿住且没压坏 | 固定默认力 | 开环 B + Astra | 闭环 + Astra | 开环 B + 真值 | 闭环 + 真值 |
|---|---|---|---|---|---|
| 训练 12 个（288） | 37% | 35% | 28% | 45% | 38% |
| 留出 4 个（192） | 12% | 31% | 40% | 43% | 25% |

**闭环没有按设计工作**：拿稳的物体也几乎一直被判成在滑（纸杯、泡沫砖、汤罐在约 180 个控制步里有 130–175 步），力被加到上限。结果纸杯被压坏，鹅蛋按真值加到 25 N 后反而掉落（77% → 6%）。留出上"闭环 + Astra"的 40% 主要来自鹅蛋：Astra 估低了它的强度，力被一路加上去，碰巧补对了，不是滑动检测在起作用。原因应该是手里物体的抖动：瞬时速度超过阈值，净位移却很小。下一步先记录信号、校准检测器（任务 K）。

### 2026-12-07-grasp-I（已完成）

结果在 `tmp-grasp-results/frontend_I/`。不用 Codex。模块 B 第 2 版：按手型比例分力；托住按 k = 8、μ̂ = 0.8；上限取信念下损坏概率 5% 的力；每指 0.3–25 N。

| 拿住且没压坏 | 固定默认力（任务 H） | B + Astra | B + 真值（参照） |
|---|---|---|---|
| 训练 12 个（288） | 37% | 35% | 45% |
| 留出 4 个（192） | 12% | 31% | 43% |
| 训练，不算面包（216） | 43% | 45% | 58% |

- **用真值几乎不再压坏**（训练 7/288，留出 0）：汤罐 0 → 100%、鹅蛋 4 → 77%、灯泡 35 → 77%、纸杯 0 → 67%；
- **面包在所有条件下都掉**：姿态问题，不是力的问题；
- **B + Astra 比 B + 真值低 10–12 个百分点**：
  - 玻璃杯、茶杯、柠檬的强度估高，被压坏；
  - 桃的质量估高，被压坏；
  - 鹅蛋、草莓的强度估低，掉落。
  - 其中一部分是 Astra 按真实物体估，而仿真设定不同：YCB 塑料水果很轻，玻璃和瓷器的损坏范围是我们定的。
- **两头冲突的物体**（桃、李子、草莓、玻璃杯、茶杯）：按真值，托住要的力也超过不压坏的上限，压在上限时大多掉落。

### 2026-12-07-grasp-H（已完成）

结果在 `tmp-grasp-results/frontend_H/`。没有用编码 agent，Astra 估计 17 个物体 × 3 次，账户周额度 33% → 34%。程序是任务 G 的 `agent_G.py`，成功 = 拿住且没压坏（每个摆放在类别范围内抽隐藏阈值）。

| 拿住且没压坏 | 固定默认力 2/1/1 N | 模块 B（第 1 版：Astra → 信念 → 分力器） |
|---|---|---|
| 训练 12 个，种子 7（288） | **37%** | 22% |
| 留出 4 个（192） | 12% | 12% |

- **固定默认力两头出错**：草莓、桃、纸杯、李子全部被压坏，灯泡压坏一半；汤罐、横放鹅蛋、面包、茶杯提起时掉落。
- **模块 B 第 1 版的三个问题**：
  - 托住裕量太小（约 k = 3–4）：泡沫砖 2 N 时 24/24，用模块的 1.2 N 掉了 17/24；
  - 8 N 上限托不住汤罐（需要约 17 N）；
  - 按刚碰到时的接触点求解，常把一根手指压到 0.1 N，合拢时脱开（纸杯 21/24，灯泡 30/48）。
- **Astra 估错的地方**：玻璃杯 12–33 N、茶杯 20–57 N（实际 1.5–4、2–5 N），茶杯 24/24 被压坏；桃、李子的质量估成 114 g 和 81 g（实际 33 g 和 25 g）。
- **估得对的地方**：草莓估成 0.3–1.1 N，拿住率从 0% 升到 63%。

### 2026-12-07-grasp-G（已完成）

结果在 `tmp-grasp-results/frontend_G/`。Codex 用了约 36 分钟、约 9 万 token，账户周额度 31% → 32%。越界检查通过。力给够（k = 8：模板在茶杯上 k = 8 比 k = 4 高 21 个百分点），评价器按真实质量和摩擦给力（只用于评价姿态，部署时拿不到）。

| 拿住率 | 模板 | 任务 F 的程序 | agent（任务 G） |
|---|---|---|---|
| 训练 12 个，新种子 7（288） | 40% | 73% | 78% |
| 留出：李子 / 灯泡 / 横放鹅蛋 / 芝麻圈（各 48） | — | — | 98 / 85 / 79 / 0% |
| 留出合计（192） | 34% | 65% | 66% |
| 额外：横放小鸡蛋（48） | 10% | 85% | 83% |

agent 按物体（训练，种子 7）：汤罐 96、草莓 92、柠檬 100、桃 96、网球 100、泡沫砖 100、编织面包 42、肉桂卷 4、凯撒面包 12、玻璃杯 100、纸杯 92、茶杯 100%。相对任务 F 只加了一条分支：高宽比 < 0.8（只在三个面包上触发）时用 −30° 包裹、偏移向内 10 mm。面包的失败几乎都是提起时脱开（凸包化的刚体面包又扁又滑）；芝麻圈只有 21 mm 高，47/48 次手指没碰到。力给够后，任务 F 程序在重物上的掉落基本消失，剩下的是姿态问题。

### 2026-12-06-grasp-F（已完成）

结果在 `tmp-grasp-results/`（commit 9113ac7）。Codex 用了约 35 分钟（限 90 分钟，自己提前停）、约 9.2 万 token，账户周额度 30% → 31%。越界检查通过：只改了 policy.py，没有跑留出集，最大力 2 N。

| 拿住率 | 模板 | 训练集最常成功 | 任务 E 的策略 | agent |
|---|---|---|---|---|
| 训练 9 个，新种子 7（216） | 48% | 49% | 88% | 78% |
| 留出：李子 / 灯泡 / 横放鹅蛋 / 横放鸡蛋（各 48） | 88 / 23 / 2 / 6% | 85 / 29 / 2 / 35% | 98 / 83 / 0 / 17% | 98 / 85 / 4 / 75% |
| 留出合计（192） | 30% | 38% | 49% | **66%** |

通过：比 frequent 高 28 个百分点，没有一个留出物体变差；横放鸡蛋从 17%（任务 E）升到 75%。规则：包围盒定中心；上截面接近圆时用圆拟合找主体；水平截面细长（宽比 > 1.15）时沿窄轴、从较短一侧用 −30° 包裹，其余三指；按高度连续调整手腕，高宽比 > 1.4 再抬高 25 mm；力保持默认 2/1/1 N，不用重试。每个分支至少覆盖两个训练物体（agent 用插桩统计）。剩下的失败是重物提起时脱开：汤罐（349 g）所有策略都是 0%，横放鹅蛋（150 g）≤ 4%，茶杯 29%（任务 E 用 4 N 时 100%），属于力的问题，应由风险后端的分力器决定。

### 2026-12-06-grasp-E（已完成）

结果在 `tmp-grasp-results/`（commit b900fda）。Codex 改写约 38 分钟（试跑时 workspace-write 沙盒挡住 GPU 和缓存，经用户同意改用 danger-full-access），用了约 10.8 万 token，账户周额度从 26% 升到 30%（共用账户，不全是本任务）。越界检查通过：只改了 policy.py，锁定文件 md5 不变，没有跑留出集。

| 拿住率 | 模板 | 训练集最常成功 | agent |
|---|---|---|---|
| 训练物体，新种子 7（96 个摆放） | 35% | 38% | 98% |
| 留出：灯泡（48） | 25% | 29% | 83% |
| 留出：横放鸡蛋（48） | 6% | 35% | 17% |
| 留出合计（96） | 16% | 32% | 50% |

按判断标准通过（比 frequent 高 18 个百分点）。agent 的规则：用点云包围盒重新定中心；不对称的宽物体（窄向宽度 > 70 mm）用上截面圆拟合找到主体、避开把手，改用倾斜 −30° 的包裹，力 4/2/2 N；其他用三指；按高宽比抬高手腕。不用重试。鸡蛋 40 次失败都是拇指没碰到，物体都被推动了约 3 mm，按规则不能重试。

### 2026-12-05-grasp-D（已完成）

- **内容**：前端评价工具（`risk_mvp/frontend/`）跑通；两个基线在 4 个训练物体和 2 个留出物体上各 24 个随机摆放。
- **结果**：
  - 单元测试 30 个通过；回归测试通过（`episode.py` 的改动不影响原来的行为）；
  - 一次完整的训练评价约 1.5 分钟；
  - 训练物体拿住率：模板 40%，训练集最常成功 33%；留出物体：模板 17%，训练集最常成功 44%；
  - 所有摆放都够得到物体；失败集中在拇指：合拢中丢失（玻璃杯、茶杯、灯泡）或始终没碰到（草莓、横放小鸡蛋）。
- **结果目录**：`tmp-grasp-results/`（提交 `00d3e5e`）：`frontend_D`、`new_D`、`task_logs_grasp`。

### 2026-12-05-grasp-C（已完成）

- **内容**：提示词版本 `exp2`（经验里加上按方向字母的成功率和训练物体上成功率最高的 5 个抓法），只问 4 个测试物体 × 2 种摆放，每个 3 次。
- **结果**：
  - 8 个测试案例上首选成功率 0.64，前 3 命中率 0.75；训练集最常成功 0.65，固定模板 0.45，最优 0.82；
  - 严格标准下 `exp2` 0.29，固定模板和训练集最常成功都是 0.20；
  - Astra 主要照抄经验里的排名，24 次首选中有 21 次在前 5 个里。
- **结果目录**：`grasp_vlm`、`grasp_eval_C`、`grasp_eval_C_strict`。

### 2026-12-05-grasp-B（原编号 2026-12-05-B，已完成）

- **内容**：选抓法改用"拿起"标准（提起超过 3.5 cm、每根施力的手指一直接触）；修复包裹（无名指和小指等其他手指碰到物体后再慢慢合拢）；提示词版本 `exp`（附上训练物体的仿真结果）。
- **结果**：
  - 回归测试通过；
  - 训练物体上，包裹（不滚转、中高度）的成功率从 27% 升到 52%，三指是 59%；
  - 全部 26 个案例上，首选成功率：Astra 0.52，固定模板 0.60，几何启发式 0.58，训练集最常成功 0.61，最优 0.87；
  - 8 个测试案例上：`exp` 0.33，`dims` 0.31，训练集最常成功 0.65。
- **结果目录**：`grasp_gt_v2`、`grasp_vlm`、`grasp_eval_B`、`grasp_eval_B_strict`。

### 2026-12-05-grasp-A（原编号 2026-12-05-A，已完成）

- **内容**：建立 108 个抓法的抓法库（手型 × 方向 × 滚转 × 高度），在 12 个刚体加横放的小鸡蛋上做标准答案扫描，每个物体 2 种摆放，每个抓法 5 个扰动点；Astra 看示意图和照片选出前 3 个抓法。
- **结果**：
  - 回归测试通过；
  - 严格标准下只有 5/26 个案例存在可行抓法；
  - Astra 首选成功率 0.11–0.12，低于固定模板 0.19 和几何启发式 0.18；主要原因是它偏爱包裹，而包裹的实现有问题；
  - 小鸡蛋 1080 次抓取只成功 11 次；
  - 能力表那张图无效（量的是连杆原点，不是指尖）。
- **结果目录**：`grasp_capability`、`grasp_regress`、`grasp_gt`、`grasp_vlm`、`grasp_eval`。
