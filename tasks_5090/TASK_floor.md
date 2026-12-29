# ForceBelief 防滑下限预测

## 当前任务

### floor-A（用户已同意，待 RTX 5090 执行）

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
