# 防滑判断快速验证

## 当前任务

### slip-B（用户已同意，待 RTX 5090 执行）

仅做滚动预警离线验证，无需新仿真、摩擦预测或视觉调用，不改控制器。只执行本节，不重跑 A。

- 沿用 A 的 565 次首抓，逐条核对物体、布局、控制方式和结局。旧软体按刚体仿真。只使用提起至任一抓取指首次失联前的连续触觉。拿稳的记录即使短暂失联仍算拿稳。
- 每帧看最近 5 帧，预测未来 10 帧内是否出现与最终失稳相关的首次接触丢失。117 条失稳轨迹仅最后至多 10 个窗口为正，其余窗口及 448 条拿稳轨迹均为负。时刻、物体编号、结局等不输入模型。
- 所有窗口跟随物体整组留出，复用 A 的 12 个特征、训练折标准化及类别等权逻辑回归。固定参数跑一次，不调参。连续两帧分数至少 0.5 时报警，只计第一次。提前 1 至 10 帧算命中，过早单列并计入报警准确率分母。拿稳期间任何报警均算误报，每次抓取最多计一次。
- 报告总体、各控制方式、逐物体的命中率、过早数、拿稳误报率、报警准确率和命中提前量中位数。三组共享布局。A 判断最终结局，B 判断短期风险，命中口径不同。回放不能证明加力可以避免失稳。

同一 bash 会话执行，按实际 5090 编号修改 CUDA_VISIBLE_DEVICES。检查失败则停止依赖步骤，保留日志并上报，不改代码或切换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
F=outputs/risk_mvp/slip_B
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
git cat-file -e '7dfe20b4^{commit}' || git fetch github 7dfe20b4638cdeeaf292c77bf8e7c9041a345cb3
nvidia-smi --query-gpu=index,name --format=csv
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_slip_{a,b}.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.slip_b 2>&1 | tee "$F/run.log"
```

核对 summary.txt、metrics.json 和 predictions.csv 的 565 行数据。失败或中止时改成真实状态和原因，上传前检查暂存区仅包含本任务。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | slip-B | 完成 | tmp-slip-B-results/slip_B | 15 件历史数据中 11 件可评分，565 条首抓，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-slip-B-results bash risk_mvp/share.sh "$F"
```

## 已完成任务

### slip-A（已完成，546ab158）

只跑历史触觉分类。无需新仿真、Astra 或摩擦预测，不改已有控制器。

- 读取历史 7dfe20b4 的三种控制方式，15 件共 1080 条。只保留首次抓取、提起开始后前 5 帧所有抓取指保持接触、结局明确的轨迹。排除重试、损伤、中止、未抓到等，剩 11 件 565 条。旧软体按刚体仿真。审计计数见 metrics.json。
- 第 5 帧末只判断一次。仅使用这 5 帧各指法向力、切向力、两者比例和变化，预测之后失稳（lost_lift 或 lost_hold，117 条）或拿稳（held，448 条）。禁止输入物体编号、仿真摩擦、姿态、后续信号和控制方式。失稳也可能由抓姿造成，不能直接断定缺力或加力能救回。
- 每次整件留出，包括其全部布局和控制方式。RTX 5090 上训练类别等权的逻辑回归，L2 系数 4，风险分数达到 0.5 报警。分数未校准。固定设置跑一次，不调参。
- 汇报总体和逐物体 AUC、命中率、拿稳误报率、报警准确率、命中时距首次失去接触的帧数中位数。单类物体 AUC 不定义。三种控制方式共享布局，另看无滑移干预的 fb 组。不能将回放结果当作闭环成功率。

同一 bash 会话执行，按实际 5090 编号修改 CUDA_VISIBLE_DEVICES。检查失败则停止依赖步骤，保留日志并上报，不改代码或切换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
F=outputs/risk_mvp/slip_A
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
git cat-file -e '7dfe20b4^{commit}' || git fetch github 7dfe20b4638cdeeaf292c77bf8e7c9041a345cb3
nvidia-smi --query-gpu=index,name --format=csv
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_slip_a.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.slip_a 2>&1 | tee "$F/run.log"
```

核对 summary.txt、metrics.json 和 predictions.csv 的 565 行数据。失败或中止时改成真实状态和原因，上传前检查暂存区仅包含本任务。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | slip-A | 完成 | tmp-slip-A-results/slip_A | 15 件历史数据中 11 件可评分，565 条首抓，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-slip-A-results bash risk_mvp/share.sh "$F"
```
