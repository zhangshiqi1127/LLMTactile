# ForceBelief 防滑下限预测

## 当前任务

### floor-C（用户已同意，待 RTX 5090 执行）

仅做两组连续施力 Full 首抓对比。复用原 5090 的 outputs/risk_mvp/hundred 网格、冻结抓姿、损伤预测和 floor-B 校准。不训练、不调用 Astra、不重跑 floor-A/B，不启动其它实验。

- 原 29 件测试物体中粗糙度为 1 的全部 12 件。充电器、透明水瓶空/半/满三种状态、棉签盒、面霜、月饼托、撒盐瓶、杯装酸奶、便携纸巾、维生素D瓶、湿巾。三种装填状态单列。此次为选定子集验证，不能代表全部物体。
- 每组重跑相同 24 个摆放，种子 8001，12 × 24 × 2 共 576 次，不允许重试。fixed 使用 floor-B 全训练组重算的原始两指和三指 k，adjusted 只将 k 乘以一级系数 1.109569。直接使用连续目标力，保留 0.25 N 下限、原损伤上限和 10% 控制余量。
- 沿用 hundred-A 的设置。仿真使用各物体清单摩擦，控制器防滑计算固定 0.8，分力器固定 0.5，不读各物体真实摩擦作控制。软体按刚体仿真。逐条核对抓姿、摆放、质量扰动、摩擦、损伤阈值、预测上限和两组施力。禁止根据结果换物体或调参。

同一 bash 会话执行，按实际 5090 编号修改 CUDA_VISIBLE_DEVICES。检查失败则停止依赖步骤，保留日志并上报，不改代码或切换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
F=outputs/risk_mvp/floor_C
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
nvidia-smi --query-gpu=index,name --format=csv
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_floor_c.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.floor_c run 2>&1 | tee -a "$F/terminal.log"
```

按组顺序独立执行。每组日志见 fixed/run.log、adjusted/run.log。断点恢复时原命令自动跳过已完成组。配对失败不得汇报有效对比。完成时确认 pairs.csv 有 288 行数据。报告 summary.txt 和 metrics.json 中拿稳、提起或保持掉落、压坏、超上限、求解失败、下限提高、挽回、退步和新增损伤，列出逐物体差异。失败或中止也上传已有结果，改写状态和原因，检查日志不含个人信息。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | floor-C | 完成 | tmp-floor-C-results/floor_C | 12 件非常光滑测试物体，连续施力 288 对首抓，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-floor-C-results bash risk_mvp/share.sh "$F"
```

## 已完成任务

### floor-B（已完成，f1cb985a）

直接读取仓库中 friction-B 的 `tmp-friction-B-results/friction_B/roughness.json`。不调用 Astra，不需要手工指定等级或方向。不启动仿真，不修改损伤分支或分力器。

- 沿用排除摄像头后的 99 件物体。等级 1 到 5 从非常光滑到非常粗糙。只用 70 件训练物体的八档首抓记录，29 件测试物体只映射最终系数，不参与校准或评分。
- 每次整件留出，重算两指、三指 k。用首次拿稳且低一档提起或保持时掉落的记录校准两种手势共用的修正系数。54 件共 677 个边界。物体等权，对数档位误差用 60% 分位损失，加对数乘数平方惩罚。系数限定在 0.5 至 2，按 log2 步长 0.05 搜索。假设越光滑所需乘数越大或相同，允许相邻等级相等。第 1 至 4 级均由数据校准，第 5 级没有样本，不外推。
- 与原公式按相同 1680 个摆放查表，报告总体及各级的拿稳、压坏、掉落次数和档位误差。旧软体按刚体仿真。未接损伤上限，不视为端到端结果。另存全部 70 件校准的系数及 99 件对应的两指、三指 k。固定设置运行一次，不根据结果调参。

同一 bash 会话执行，按实际 5090 编号修改 CUDA_VISIBLE_DEVICES。检查失败则停止依赖步骤，保留日志并上报，不改代码或切换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
F=outputs/risk_mvp/floor_B
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
nvidia-smi --query-gpu=index,name --format=csv
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_{force_floor,floor_b}.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.floor_b 2>&1 | tee "$F/run.log"
```

核对 calibration.json 的前四级系数及样本数，第 5 级应为未校准，确认固定 k 拿稳 751、压坏 116。检查 summary.txt、metrics.json、folds.json 和 predictions.csv 的 1680 行数据。失败或中止时改成真实状态和原因，上传前检查暂存区仅包含本任务。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | floor-B | 完成 | tmp-floor-B-results/floor_B | 复用 99 件粗糙度，70 件逐物体留出，1680 个摆放离线查表，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-floor-B-results bash risk_mvp/share.sh "$F"
```

### floor-A（已完成，edc44c90）

仅验证新增防滑分支。复用 tmp-hundred-results/hundred_review 的八档数据。不跑仿真、不请求 Astra、不重训损伤分支、不动现有控制器。保留 30 件测试物体，不用于本次训练或评分。

- 对齐 70 件训练物体的 1680 个摆放、13440 次首抓。54 件的 677 个摆放在首次拿稳的前一档发生提起或保持掉落，用首次拿稳档作为离散下限标签。其余 732 个从未拿稳、121 个最低档拿稳、150 个边界不明确，不提供监督。该标签不等于精确物理阈值。
- 复用视觉材质、结构、易碎等级及置信度，加入重量、尺寸、手型、抓姿偏移和接近方向。无粗糙度输入。禁止把真实摩擦、仿真质量扰动、损伤阈值、实际受力和抓取结果作为模型输入。
- 逐物体留出 70 折。每折在 5090 上用物体等权岭回归学习首次拿稳档相对重力的对数，正则强度 10。记录残差标准差，取残差 60% 分位作为余量。对照沿用 hundred-A 原标注和 60% 分位，每折排除当前物体重算两指、三指 k。保持固定设置，不根据结果调参。
- 报告可辨识样本上按物体等权的平均绝对档位误差，以及全部 1680 个摆放的拿稳、提起或保持掉落、压坏次数。连续预测取对数距离最近的实测档，同距选低档。32 N 超过电机上限，仅用于辨识边界，查表最高选 16 N。两组均不接入损伤上限或分力器，结果只代表离线选档。旧软体按刚体仿真。

同一 bash 会话执行，按实际 5090 编号修改 CUDA_VISIBLE_DEVICES。检查失败则停止依赖步骤，保留日志并上报，不改代码或切换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
F=outputs/risk_mvp/floor_A
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
nvidia-smi --query-gpu=index,name --format=csv
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_force_floor.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.force_floor 2>&1 | tee "$F/run.log"
```

核对 summary.txt、metrics.json、folds.json 和 predictions.csv 的 1680 行数据。失败或中止时改成真实状态和原因，上传前检查暂存区仅包含本任务。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | floor-A | 完成 | tmp-floor-A-results/floor_A | 70 件逐物体留出，1680 个摆放离线查表，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-floor-A-results bash risk_mvp/share.sh "$F"
```
