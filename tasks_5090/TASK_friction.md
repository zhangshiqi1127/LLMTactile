# 滑动摩擦系数预测

## 当前任务

### friction-B（用户已同意，待 RTX 5090 启动）

只在 friction-A 输入上加一列五级粗糙度。对 99 件各问一次 Astra，使用项目指定模型和推理强度，输入仅为原三视图、名称和重量。判断侧面接触的外层，1 非常光滑，5 非常粗糙。旧 52 件从仓库读取，新增 47 件需要保留 hundred-A 在 outputs/risk_mvp/hundred/photos 的原图。脚本先核对照片哈希，再调用模型。中断后重跑同一命令，已有回答会复用。不要手动修改判断。

沿用 A 的 36 件训练、16 件测试、正则强度和评分方式，另 47 件仅预测。读取已上传的 A 预测逐件比较，不重跑 A、不调参、不启动仿真或 friction-C。重点比较 B、A 和固定 0.5 的测试平均绝对误差和高估至少 50% 的件数。

#### 运行


同一 bash 会话逐步执行。先确认 GPU 编号，若不是 0 则修改 CUDA_VISIBLE_DEVICES。同步、设备检查或测试失败时停止依赖步骤，记录错误并上传已有日志，不改代码，不换 CPU。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
F=outputs/risk_mvp/friction_B
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_friction_{a,b}.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.friction_b 2>&1 | tee "$F/../friction_B_private.log"
```

#### 回传

原始调用日志和终端日志留在本机，失败时仅在结果目录写脱敏的错误摘要。确认 roughness.json 有 99 件，summary.txt、metrics.json、predictions.csv 和 model.json 齐全，预测表应有 99 行数据。回报测试误差、高估件数及鸡蛋和大小饼干的粗糙度、A/B 预测和实测值。失败或中止时把下方状态和说明改成实际情况。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | friction-B | 完成 | tmp-friction-B-results/friction_B | 滑动系数离线预测，训练 36 件，测试 16 件，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-friction-B-results bash risk_mvp/share.sh "$F"
```

## 已完成任务

### friction-A（已完成，6374b9b3）

只做离线预测。复用 hundred-A 的 Astra 材质、结构、易碎等级和置信度，以及重量和三边长度。不要调用 Astra、启动仿真、修改控制器或覆盖资产参数。其他任务保持原状。

沿用 hundred-B 的 70 / 29 划分。只使用当前物体的测量记录，训练 36 件、测试 16 件。旧数据包括单次测量，逐件保留证据等级。水瓶和肥皂盒的状态未确认，共享值、旧样本、类比值等也不参与拟合或评分。其余 47 件只输出预测。目标是滑动接触系数，不能据此直接判断静摩擦或抓取成功率。

用固定正则强度 4 的岭回归预测 log μ。训练组逐件留一，每折只用其余物体做标准化和拟合。测试组用全部 36 件训练后一次预测。主指标为 16 件测试物体的平均绝对误差，与训练中位数和原固定值 0.8、0.5 比较。另列标记为 repeat 的 12 件和高估至少 50% 的件数。鸡蛋测量标为 weak，保留在主指标内。禁止看测试结果调参。

#### 运行

同一 bash 会话逐步执行。先确认 GPU 编号，若不是 0 则修改 CUDA_VISIBLE_DEVICES。同步、设备检查或测试失败时停止依赖步骤，记录错误并上传已有日志，不改代码，不换 CPU。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
PY=.venv/bin/python
F=outputs/risk_mvp/friction_A
mkdir -p "$F"
git rev-parse HEAD | tee "$F/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' 2>&1 | tee "$F/device.log" &&
"$PY" -m pytest -q risk_mvp/tests/test_friction_a.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.friction_a 2>&1 | tee "$F/run.log"
```

#### 回传

确认 summary.txt、metrics.json、predictions.csv 和 model.json 齐全，预测表应有 99 行数据。回报测试误差、高估件数及鸡蛋和大小饼干的预测和实测值。失败或中止时把下方状态和说明改成实际情况。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | friction-A | 完成 | tmp-friction-A-results/friction_A | 滑动系数离线预测，训练 36 件，测试 16 件，见 summary.txt。" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-friction-A-results bash risk_mvp/share.sh "$F"
```
