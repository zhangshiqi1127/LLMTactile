# 触觉修正快速验证

## 当前任务

### friction-C（用户已同意，待 5090 回放）

仅做历史数据离线回放，不训练、不仿真、不调用 Astra，不改控制器。独立于正在进行的 friction-B。视觉初值固定用 friction-A 的 predictions.csv，其中参与训练的物体使用留一预测。只在 5090 机器执行，回放是 NumPy 数值计算。

- 从 Git 历史 7dfe20b4 读取 15 件物体三种控制方式的 1080 条末次轨迹。排除重试后只剩末次的 239 条，评估 841 条可确认首抓。保留没有足够信号的记录，沿用视觉初值。分别报告三组和汇总，布局有重复。旧软体按刚体仿真。
- 仿真每次随机赋予摩擦系数，以该次记录的 mu 评分。与实物测量值无对应关系。只评估触觉能否改进估计，不据此推断真实摩擦预测能力、滑动起点或成功率提升。
- 从提起开始，首次任一抓取指失联前停止。只用已观察到的逐指法向力、切向力和接触状态。五帧内法向力至少 0.2 N，取各指切向力与法向力比值的中位数，选其中最大值。超过初值则上调。低于初值且该指法向力极差至少为均值的 20%、比值极差不超过中位数的 10% 时，暂按疑似滑移处理，取初值与该比值的均值。仅用最后一次有效修正评分。此规则待验证，不调参。
- 重点报告前后平均绝对误差、高估数及比例。对初值高估且提起或保持时掉落的记录，报告首次失联前下调数、其中最终误差减小数和提前帧数。另报没高估且拿稳时的误下调。原先没有高估达到 50% 的首抓，无法检验这种极端情况。

同一 bash 会话执行，按实际 5090 编号修改 CUDA_VISIBLE_DEVICES。检查失败则停止依赖步骤，保留日志并上报，不改代码或切换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
F=outputs/risk_mvp/friction_C
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
git cat-file -e '7dfe20b4^{commit}' || git fetch github 7dfe20b4638cdeeaf292c77bf8e7c9041a345cb3
nvidia-smi --query-gpu=index,name --format=csv
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_friction_c.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.friction_c 2>&1 | tee "$F/run.log"
```

核对 summary.txt、metrics.json 和 replay.csv 的 841 行数据。失败或中止时改成真实状态和原因，上传前检查暂存区仅包含本任务。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | friction-C | 完成 | tmp-friction-C-results/friction_C | 15 件历史仿真回放，841 条可确认首抓，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-friction-C-results bash risk_mvp/share.sh "$F"
```
