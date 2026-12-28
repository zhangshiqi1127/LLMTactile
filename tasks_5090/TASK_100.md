# 百件首次抓取

## 当前任务

### hundred-A（用户已同意，RTX 5090）

按顺序完成资产检查、训练和首次抓取对照。所有计算均在原 5090 仓库执行，禁止在 Mac 或其他显卡代跑。不要同时启动其他抓取任务。保留本机已有改动和上次输出。

- 固定划分在 `docs/dataset_100_split.json`。旧 52 件全部进入训练。新增 48 件按手机/仿真来源及刚体/软体分层，种子 100，在排序后的手机刚体、手机软体、仿真刚体、仿真软体中依次抽 10、2、4、2 件加入训练。透明瓶和肥皂盒的不同装填状态各自同组，余下 30 件全新测试。禁止按结果换组。
- 使用最新百件表的质量、摩擦和损伤区间。按原流程质量倍率 0.8–1.2，每次判损阈值在区间内按对数均匀取样；摩擦改用清单 mu_used，不再随机覆盖。31 件 FEM 类本轮按刚体近似，单列结果，按持续力判损。鸡蛋立在固定托座，仅转动，不独立横移。单片薯片沿用原支撑。其余布局按原规则。
- 每件正式评价 24 个新摆放，无重试。正式阶段按组串行，训练物体种子 7001，留出物体种子 8001。所有方法用相同摆放。抓姿和力控均冻结后再看测试成绩，不根据测试结果调参。失败物体保留在分母里。
- 测试不通过、模型预检失败、分组或版本错误时停止依赖步骤。只记录问题，不改代码。不覆盖已完成批次。中断后在相同仓库恢复第 0 步的环境变量，再从未完成的阶段继续。无法继续时按第 6 步上传已完成部分。

#### 0. 同步与环境

在同一个 bash 会话运行，确认显卡空闲。先用 restore.py --check；缺文件时按 dataset_release/100/README.md 用资产恢复环境完成 restore.py 并复查，不能跳过或换模型。保留原 52 件 ycb 网格和 outputs/risk_mvp/censor_K/assets 中的新版草莓。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
A=outputs/risk_mvp/hundred
mkdir -p "$A/logs"
git rev-parse HEAD | tee -a "$A/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

将下方 0 改成实际 5090 编号。后续函数保留退出码；每条检查通过再继续。

```bash
export CUDA_VISIBLE_DEVICES=0
hundred_stage() { "$PY" -u -m risk_mvp.frontend.hundred "$@" 2>&1 | tee -a "$A/logs/$1.log"; }
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" dataset_release/100/restore.py --check
"$PY" -m pytest -q risk_mvp/tests/{test_hundred,test_egg_stand,test_censor_s}.py | tee "$A/logs/tests.log"
```

#### 1. 检查摆放和视觉

```bash
hundred_stage prepare && hundred_stage render
```

prepare.json 需有 100 件且全部 stable，特别核对鸡蛋的位移、倾角和高度。需确认鸡蛋在托座上且手碰托座计碰桌，不能把非凸托座合成实心凸包。新增物体会尝试修正初始放置朝向；仍不稳定则停止并报告，不删物体。已有 protocol.json 的续跑无需再 prepare。

执行者检查 check_1.png 到 check_4.png 的 48 张三视图，每行左到右为正、侧、俯。确认外观正确，无错误占位、裁切或遮挡。通过后执行：

```bash
hundred_stage ask && hundred_stage init
```

原 52 件复用 O 的五级和 S 的材质结构。新增 48 件按原提示词和默认模型各问两次，分别询问等级及结构，不提供尺寸、答案或阈值。可原命令续问，不因标签不理想重问。确认 grades5.json 和 attributes.json 各 100 件。

#### 2. 在 70 件上重新开发 PoseCoder

只在此阶段让编码 agent 优化独立工作副本，不改仓库里的默认策略。按原有 model 和 effort 先检查。用种子 100、101，k=8，不判损，取两个种子的首次拿住总次数。首次 init 从 O02 开始，确认工作副本与 O02 一致后执行基线，续跑不要覆盖已有工作。

```bash
cmp "$A/policy.py" risk_mvp/frontend/policies/agent_O02.py
bash risk_mvp/codex_agent.sh --sandbox read-only 'Reply with the single word: ok' > "$A/logs/model_check.log" 2>&1
hundred_stage dev --seed 100 && hundred_stage dev --seed 101
```

确认模型预检答复为 ok，两个基线各 1680 次。保留足够时间给两个完整开发种子，编码阶段最多 6 小时。可在没有改进时提前结束。只运行这一次编码任务。

```bash
DEADLINE=$(date -d '+360 minutes' '+%F %H:%M')
timeout 375m bash risk_mvp/codex_agent.sh --sandbox danger-full-access "阅读 risk_mvp/frontend/AGENT_hundred.md，严格按该文件，在 70 件训练物体上改进抓姿。只可改 outputs/risk_mvp/hundred/policy.py，截止本机时间 $DEADLINE。不得查看测试物体或测试成绩，不改跟踪文件，不提交推送。" > "$A/logs/agent.log" 2>&1
```

检查 notes.txt、策略差异和开发日志。若双种子没有更好版本，明确报告并恢复 O02 副本后冻结，不冒充已改进。已有完整的相同策略、相同种子结果无需重跑。freeze 会核对策略版本及两次完整评价。

```bash
hundred_stage freeze
```

#### 3. 采集与 ForceBelief 重训

```bash
hundred_stage data && hundred_stage fit
```

只用 70 件训练物体，种子 102，0.25、0.5、1、2、4、8、16、32 N 八档，13,440 次。检查有效接触样本量、无有效接触物体和五个成员各 3000 步。使用五级、材质和结构，先验只用删失观测拟合。重新拟合两指、三指防滑系数。确认 translator.pt、training.json、need.json 和 force.json 已生成。

#### 4. 只评估抓姿

```bash
hundred_stage pose
```

同一套冻结候选中比较第一个（原始抓法）、随机、预测最省力。三档 k=8、4、2，按 A 的规则，最低拇指 0.25 N，按手型比例，最高 25 N，不判压坏。主报 k=8 和三档均值。共 21,600 次。与联合实验分别汇报。

#### 5. 联合首次抓取

```bash
hundred_stage eval && hundred_stage report
```

开启损伤判定。四组共 9,600 次。沿用 T 的固定第 20 分位 × 0.9、最高 25 N，关闭滑移收紧。不跑 U、V 或在线更新。单组失败会继续其他组，临时故障恢复后仅重启对应阶段，已完成分组跳过。只重建表格用 report。

| 方法 | 抓姿 | 力 |
|---|---|---|
| single_fb | 第一个候选 | 与完整方法相同 |
| fixed2 | 预测最省力 | 拇指 2 N，其他手指按比例 |
| alloc_q10 | 预测最省力 | 下限用第 10 分位，分力器求解 |
| full | 预测最省力 | 重拟合的防滑下限和损伤上限，分力器求解 |

#### 6. 报告与上传

完成每阶段向用户报进度。先报告 30 件全新测试，再报 70 件训练和全部 100 件；表中分开列刚体和按刚体近似的软体。列出首次无损成功、压坏、掉落、未抓到、中止，单列鸡蛋与同一物体不同装填状态。给出失败最多物体和求解警告。若未跑齐，报告具体出错批次和错误，不给不完整总成绩。

上传前核查无个人信息、凭证、模型、授权受限网格及私有日志。只复制必要结果和冻结代码，完整模型、开发过程和资产留本机。修改下面的实际状态与一句话结果后提交。

```bash
R=outputs/risk_mvp/hundred_review
mkdir -p "$R"
for f in "$A"/*.json "$A"/revision.txt "$A"/notes.txt "$A"/check_*.png; do
  if [ -f "$f" ]; then cp "$f" "$R/"; fi
done
if [ -f "$A/frozen.py" ]; then cp "$A/frozen.py" "$R/frozen.py.txt"; fi
for group in pose data eval; do
  if [ -d "$A/$group" ]; then
    (cd "$A" && find "$group" -type f \( -name '*.json' -o -name '*.txt' -o -name '*.csv' \) -exec cp --parents {} ../hundred_review/ \;)
  fi
done
echo "$(date -u '+%F %H:%M') | 5090 | hundred-A | 完成 | tmp-hundred-results/hundred_review | 100 件首次抓取各组通过配对" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-hundred-results bash risk_mvp/share.sh "$R"
```
