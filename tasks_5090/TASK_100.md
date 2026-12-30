# 百件首次抓取

## 当前任务

### hundred-K（用户已同意，仅继续优化 PoseCoder）

以 hundred-E 第 5 轮冻结策略为起点，使用 GPT-6.3 Astra Ultra，不降级。按 98 件的划分，每轮只评完整的 59 件训练物体。39 件测试物体、塑料碗、白瓷碗及摄像头均不参加。不开 ForceBelief，不跑端到端、baseline、消融或旧版复测。

#### 启动

使用原 5090 仓库，保留 D 资产、E 冻结文件和逐轮反馈、J 居中训练记录。核对 GPU 编号后只启动一次。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
K=outputs/risk_mvp/hundred_K
bash risk_mvp/run_hundred_k.sh
```

- 核对 E v5 的 SHA-256 前缀 cac266ec。保留原物体点云和充足施力 k=8，使用 E 的首抓拿稳判据，不判损、不重试。每件 61001、61002 各 24 次，每轮共 2832 次。每轮全部评完才把反馈交给下一轮。沿用 E 的 2 至 5 轮及连续两轮无提升停止条件。
- 按场景中固定绿色方块的实际位置和大小检查进手及合拢。小饼干、单片薯片与方块同心，只有物体随机旋转。其余物体保留原摆放。不得写死抓取方向或为某件物体手调规则。
- CPU 选姿与 GPU 仿真并行，自动按可用显存调度，最多 8 个 GPU 进程。每轮重新选姿，整批输入和选中动作一致才复用。已有同摆放成绩直接读 E 和 J 的训练记录。时间和进度见 `$K/run.log`，各轮编码见 `$K/rounds/v*/agent.log`。进程结束后可按原命令续跑。资源不足时可降低并发，如 `HK_CPU=8 HK_GPU=3 bash risk_mvp/run_hundred_k.sh`。不清缓存，不自行改代码，不重跑旧实验。
- 只在 K 目录冻结最佳版本，保留 E。报告每轮实际仿真数、复用数、总成功率、支座物体和退步物体。未提高也据实报告。

#### 回传

完成后核对各轮分母为 2832。只回传摘要和状态，完整反馈、抓姿、逐次记录、日志和模型保留在 5090。若失败或中断，只写当前进度及关键错误，按实际状态登记。下列命令用于成功时。

```bash
mkdir -p tmp-latest
cp "$K/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | hundred-K | 完成 | tmp-latest/summary.md | 59 件完整训练，策略和记录在 outputs/risk_mvp/hundred_K。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "hundred-K 绿色方块几何与 59 件抓姿训练摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

## 暂停的任务（不执行）

### hundred-H（单碗优化已暂停，保留当前记录）

**先结束双碗任务。** 若 hundred-G 尚未结束，立即停止该任务的主进程及本次启动的子进程，不等第四轮完成。仅处理能确认属于本次 G 的进程，不动其它任务。若已停止或完成则不重启。保留全部策略、缓存和断点。在 STATUS.md 如实登记 G 的实际结束状态，已有结束记录就不重复追加。

只优化训练物体 `ds_ext_008_plastic_bowl`。不使用白瓷碗，不启动其他物体、测试集、对照、消融、损伤预测或端到端评测。H 独立保存候选，不替换原程序。禁止按物体名称、编号、固定尺寸、摆放或种子写特例。

#### 启动

使用 G 成功时的原 5090 工作区、客户端与账号。确认显卡编号，保留 D 的准备记录和网格、G 的 protocol.json 与 rounds/v3 的 policy.py、version.json、feedback.json。只读取 G 第三轮塑料碗的训练反馈，首轮直接改进，不另跑起点。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
H=outputs/risk_mvp/hundred_H
bash risk_mvp/run_hundred_h.sh
```

- 核对起点程序与 G 第三轮反馈哈希一致，用户上次看到的塑料碗成绩为旧判据 18/48。若不一致，先找原文件并报告，不自行从零开发。对照 G 的 v1、v2、v3 的 notes.txt 和 policy.py，向用户简述实际新增或修改的通用规则，区分代码改动和未经验证的效果归因。无须为此执行任何策略。
- 编码 agent 使用 `gpt-6.3-astra` 和 `ultra`，不降级。只交付局部函数 local.py。原常规候选及其评分保留，未发现局部壁段时使用 G 的原始分支。若局部候选参与竞争，其他物体上的选姿仍可能变化，不能将结果当作整体泛化成绩。
- 每轮只做两批，每批 24 个环境，种子 61001 和 61002，k=8、首抓、不重试、不判损。CPU 并行选姿，显存足够时两批仿真并行。只复用 H 已具备完整保持记录且整批输入相同的结果。最多五轮，全部同侧拿稳、连续两轮无改进或两轮后编码 agent 确认没有有效改动时结束。
- **选版判据**为同侧夹持且完全离台。提起完成时及随后两秒的 120 个控制步，碗网格最低点均高于桌面，碗未接触桌面或支撑物，且每个时刻至少一根手指末端承力超过 0.05 N。允许倾斜、旋转和换指。实际同侧夹持沿用 G 对合拢、提起及保持末的三次触点判断。先比较同侧拿稳数，再比较全部拿稳数。原中心抬升超过 35 mm 等判据在同一回合并行记录，仅供核对。
- 查看 `$H/run.log`、各轮 agent.log 和 feedback.json。遇到资源不足，等原进程结束后可用 `HH_CPU=8 HH_GPU=1 bash risk_mvp/run_hundred_h.sh` 续跑。不要删缓存、改代码、复跑 G 或同时启动两个入口。

#### 回传

核对 `$H/summary.md`、`selected.json` 和 `candidate.py`。摘要要列每轮完整离台与原判据成绩，单列旧未抬够中实际通过的次数。仅覆盖摘要并追加状态。轨迹随每个回合保留在 5090 本地 cache 下的 records[].hold_check，原程序、局部改动和逐次数据不随摘要上传。失败或中止时改写实际进度、关键错误和状态，不用不完整数据报整轮成绩。下列完成命令仅在成功时使用。

```bash
mkdir -p tmp-latest
cp "$H/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | hundred-H | 完成 | tmp-latest/summary.md | 塑料碗局部优化完成，程序和轨迹留在 outputs/risk_mvp/hundred_H。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "hundred-H 塑料碗离台与稳定夹持摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

### hundred-G（停止双碗优化，保留断点）

只跑这一项。原训练组塑料碗 `ds_ext_008_plastic_bowl` 加上补充的 GSO 白瓷圆碗 `g_porcelain_coupe`，两件用同一套程序共同优化。原 60/39 分组不变。餐盒、小饼干及其它物体不跑。禁止另跑 F、对照、消融、全量训练、测试集、力控训练和端到端评测。

#### 启动

在 5090 原仓库用 bash。沿用 F 成功调用的客户端和账号。确认 CUDA_VISIBLE_DEVICES 对应 RTX 5090。保留 D 的网格和准备记录、F 的 protocol.json。白瓷圆碗原包和参数在 dataset_release/hundred_G，入口自动核对和解出，不需要另行下载。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
G=outputs/risk_mvp/hundred_G
bash risk_mvp/run_hundred_g.sh
```

- F 在第三轮中止，未冻结。以完整第 2 轮 `tmp-hundred-F-review/rounds/v2/policy.py` 为起点（SHA-256 前缀 594b0fbd）。首轮直接改进，复用已有训练反馈。使用 `gpt-6.3-astra` 和 `ultra`，不能降级。编码 agent 不见资产、物体编号、物理真值或留出数据。不得指定物体专用手势、手指分工、夹持点或选姿结果。
- 每版两件各 48 次，共 96 次。训练种子 61001 和 61002 各 24 个摆放，首次抓取，k=8，关闭重试及判损。沿用 F 的观测、噪声和接触接口。白瓷碗质量按材料体积和参考密度估算约 781 g，摩擦参考陶瓷马克杯，并非该碗实测值。首次建场就核验碰撞内腔，不额外起仿真。
- 局部候选与常规候选独立生成，统一排序。保存截断前提交的候选、来源、评分、淘汰原因、触点和执行结果。记录闭合、提起、保持结束的受力接触。总拿稳沿用旧标准；同侧夹持拿稳还要求三个时刻有同一对指在同侧内外表面受力，属于几何诊断。旧缓存无接触记录时只计总拿稳。
- 优先提高两件中较低的同侧拿稳数，再看合计同侧拿稳数、总拿稳数和中间阶段的接触。最多五轮；全部同侧拿稳、连续两轮没有改善或已有两轮反馈且编码 agent 判断没有有效改进时结束。只保存本次训练候选，不替换任何原策略。两件都参与优化，不作独立测试结论。
- 只启动一个入口。CPU 按摆放并行选姿，两物体双种子最多四批并行仿真。整批执行输入完全相同才复用，未完成的 F 第三轮计划不当作结果。日志见 `$G/run.log`、`$G/rounds/v*/agent.log`。原进程结束后可在原目录续跑；资源不足可用 `HG_CPU=8 HG_GPU=2 bash risk_mvp/run_hundred_g.sh`。不删除缓存、不自行改代码。失败要记录实际步骤和错误，不缩小范围当完成。

#### 回传

成功时核对 `$G/summary.md`、`selected.json` 和 `candidate.py`。只覆盖摘要，分别报告两件的局部提议、选中、实际接触和首抓拿稳数。候选明细在各轮 `<seed>/<id>/plans.json` 的 audits，实际接触在 `$G/cache/<id>/<seed>/<key>.json` 的 records[].contacts，完整数据与程序均留在 5090。若失败或中止，按实际状态填写摘要和状态，不能用部分数据报全轮成绩。以下完成命令仅在成功时使用。

```bash
mkdir -p tmp-latest
cp "$G/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | hundred-G | 完成 | tmp-latest/summary.md | 两件物体共同优化完成，程序与抓取记录留在 outputs/risk_mvp/hundred_G。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "hundred-G 两件物体局部抓取结果" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

### hundred-B（原计划，暂停）

只跑 Full，不跑单模块、消融、对照组或新训练。复用 A 已有的冻结抓姿、损伤先验、10% 控制余量和 70 件训练物体的八档采集。用清单 mu_used 重新校准两指和三指的防滑需求系数，保留 A 的分位数。计算防滑下限和逐步分力都使用该物体的 mu_used。这个设置假定控制器知道物体摩擦，部分是估计值。不要改资产原参数。

- 大小饼干只复用 ph_crisps 已有的 5 cm 方块配置（phone15.SUPPORTS），禁止新造支座。保留原来的随机布局。除垫高外不改抓姿代码，鸡蛋保留固定托座。
- 用户在 A 结束后决定排除电脑摄像头 h_ss_webcam。保留原始 100 件清单和 A 的原始成绩。B 训练组仍为 70 件，测试组为 29 件。每件 24 次相同布局，先测试 696 次、再训练物体 1680 次，仅首次，软体按刚体，按持续力判损。
- 只有饼干的摆放条件变化。指标按相同 99 件比较，并另列不含两块饼干的 27 件留出物体。不能把饼干结果变化全部归因于摩擦。不要根据结果改参数。

#### 1. 同步与检查

在原 5090 仓库用同一 bash 会话。保留 outputs/risk_mvp/hundred 中的全部资产和 A 的记录。拉取冲突、资产缺失、设备错误、测试或配对失败时，记录并上报，不自行改代码或换设备。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
B=outputs/risk_mvp/hundred_B
mkdir -p "$B"
git rev-parse HEAD | tee -a "$B/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

根据实际编号指定唯一一张空闲 RTX 5090，以下以 0 为例。

```bash
export CUDA_VISIBLE_DEVICES=0
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())'
"$PY" -m pytest -q risk_mvp/tests/test_hundred_b.py | tee "$B/tests.log"
```

#### 2. 校准与首次抓取

```bash
"$PY" -u -m risk_mvp.frontend.hundred_b run 2>&1 | tee -a "$B/terminal.log"
```

每批通过配对检查后写 done.txt。临时中断可恢复环境后原命令续跑，不删除已完成标记。测试批完成先汇报。日志见 eval/full_{test,train}/run.log。已有两批结果可单独用 report 汇总。

#### 3. 结果

报告新旧两指、三指系数、同口径 A 和 B 的 train、test、all、test_without_cookies 及三档摩擦统计。说明摄像头排除前 A 为 405/720，排除后 A 为 405/696。列出新增压坏和挽回的物体。单列鸡蛋、大小饼干和三种装填状态的水瓶。鸡蛋与两块饼干的逐帧接触、法向力、切向力和手内相对位置在 eval/full_test 的对应 CSV，区分合拢丢接触和提升失败。检查求解警告和失败次数。

失败也上传已有结果，按实际情况改写状态及说明。不要上传含凭证或个人信息的日志。

```bash
echo "$(date -u '+%F %H:%M') | 5090 | hundred-B | 完成 | tmp-hundred-B-results/hundred_B | 99 件 Full 配对通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-hundred-B-results bash risk_mvp/share.sh "$B"
```

### hundred-F（第三轮已中止，不执行）

从本机已冻结的 hundred-E 第 5 轮继续。全部 60 件训练物体都要参加每轮迭代。只执行 F，不单跑 E 或其它基线，不跑消融、测试组、八档采集、ForceBelief 和端到端实验。

#### 启动

在原 5090 仓库用 bash。使用 E 成功时的客户端及账号。查看显卡编号并设置 CUDA_VISIBLE_DEVICES。保留 D 的准备记录、网格和 E 的 frozen.py、pose.json、rounds/v5/feedback.json。不要从其它机器重建这些结果。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
F=outputs/risk_mvp/hundred_F
bash risk_mvp/run_hundred_f.sh
```

- 首轮核对 `$F/rounds/v1/agent.log` 使用 `gpt-6.3-astra` 和 `ultra`。启动脚本沿用 E 的专用模型配置。校验 E 冻结版本以 cac266ec 开头，直接读取其 60 件训练反馈；首轮即修改，不另跑起点。若客户端不支持，禁止降级。
- 物体在原始三角面采样 8192 点，保留测量噪声。环境 32768 点，桌面和固定支座分别建模。手部沿进手和闭合路径检查物体表面、台面与支座。接触记录按各接触点的受力方向定向，桌面和支座按独立链接识别。保留原有 Genesis 碰撞资产及摩擦，表面点云不能恢复物理模型已经省掉的细节。
- 训练种子 61001、61002，各 24 个摆放。每轮 2880 次首抓，k=8，软体按刚体，不判损、不重试。39 件留出物体不评测。按全部训练回合的拿稳数选版；同分时优先减少零成功物体，再减少无可行候选的回合。至少两轮、最多五轮，连续两轮没有改善，或两轮后编码 agent 确认没有有效改动时提前结束。
- 只启动一个入口。CPU 并行生成抓姿，5090 同时执行准备好的批次。每件两个种子共用场景并分别重置；每轮重算所有选姿，只有 F 内整批布局、观测及计划完全一致时才复用原结果。日志见 `$F/run.log` 和各轮的 `feedback.json`。默认按可用显存及 CPU 核数并发，必要时等原进程结束后用 `HF_GPU=4 HF_CPU=8 bash risk_mvp/run_hundred_f.sh` 续跑。保留原目录，完成的轮次和批次不重跑，不自行改代码。

#### 回传

检查 `$F/summary.md`、`$F/pose.json`、`$F/frozen.py`。摘要要含每轮全 60 件的成绩、冻结版每件失败分类及策略版本。只覆盖一份摘要，逐回合数据、点云、开发记录和程序保留在 5090。若失败或中止，摘要写失败步骤、已完成进度和关键错误，按实际状态登记并上传。下面的完成命令仅用于成功时。

```bash
mkdir -p tmp-latest
cp "$F/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | hundred-F | 完成 | tmp-latest/summary.md | 全部步骤通过，冻结抓姿与完整记录在 outputs/risk_mvp/hundred_F。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "hundred-F 表面与环境点云训练摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

## 已完成任务（仅记录，不执行）

### hundred-J（已完成，居中后的大饼干、小饼干和单片薯片）

使用冻结的 hundred-E 第 5 轮。仅运行下表五批，各 24 次首抓，共 120 次。不得启动整个 hundred-I、任何其它物体、训练、模型调用、对照或消融。

| 物体 | 编号 | 与原记录一致的种子 | 次数 | 居中前原判据 |
|---|---|---|---:|---:|
| 大饼干 | h_big_cookie | 8002 | 24 | 0/24 |
| 小饼干 | h_small_cookie | 61001、61002 | 48 | 1/48 |
| 单片薯片 | ph_crisps | 61001、61002 | 48 | 32/48 |

#### 启动

在原 5090 仓库用 bash。保留 D 的资产缓存和 E 的 frozen.py、pose.json 和 protocol.json，使用仓库中 tmp-cookie-review 作为居中前的只读记录。核对显卡编号后只启动一次。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
J=outputs/risk_mvp/hundred_J
bash risk_mvp/run_hundred_j.sh
```

- 程序核对冻结文件（SHA-256 前缀 cac266ec）。50 mm 方块的位置和方向完全固定，物体初始水平中心与方块中心重合，只有物体绕中心随机旋转。保留原偏航、测量噪声、物体参数及质量扰动。不得指定夹持方向。
- 沿用 E 的观测、选姿与充足力规则，k=8，不判损、不重试、不接入 ForceBelief。原判据和整件离台保持两秒的判据来自同一回合。另记录合拢、提起和保持末的受力触点，不增加抓取次数。小饼干和薯片的旧记录缺少完整离台轨迹，不补跑。
- CPU 并行选姿，5090 按可用显存最多并行五批。日志见 `$J/run.log`。完成一批保存一批，原进程已结束后可按原命令续跑。资源不足可用 `HJ_CPU=8 HJ_GPU=2 bash risk_mvp/run_hundred_j.sh`。不清目录，不自行改代码。仅汇总完整数据可用 `FRONTEND_HOLDOUT=1 .venv/bin/python -m risk_mvp.frontend.hundred_j report`。

#### 回传

核对 `$J/summary.md` 中三件物体分别为 24、48、48 次，逐件列出居中前后原判据、居中后的完整离台判据及失败分类。只上传摘要和状态。逐次计划、接触记录、保持轨迹、日志都保留在 5090。若失败或中止，只回传进度和关键错误并登记实际状态，不把部分数据当完整结果。下列命令仅用于成功时。

```bash
mkdir -p tmp-latest
cp "$J/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | hundred-J | 完成 | tmp-latest/summary.md | 居中首抓仅三件共 120 次，原始记录保存在 outputs/risk_mvp/hundred_J。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "hundred-J 大小饼干与单片薯片居中首抓摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

### hundred-I（已完成，三件物体改为居中前的记录）

只用 [98 件名单](../docs/dataset_98_split.json) 的 39 件测试物体。每件 24 次首抓，共 936 次。不得重跑 59 件训练物体、修改策略、选择新版本、调用编码 agent 或视觉模型、重训、接入 ForceBelief 或增加对照和消融。G 和 H 均保持暂停。

#### 启动

在 5090 的原仓库用 bash。保留 hundred-D 网格与准备记录，以及 `outputs/risk_mvp/hundred_E/` 下的 frozen.py、pose.json 和 protocol.json。核对显卡编号后执行。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
I=outputs/risk_mvp/hundred_I
bash risk_mvp/run_hundred_i.sh
```

- 程序仅接受 E 第 5 轮冻结版本（SHA-256 前缀 cac266ec）。沿用 E 的带噪凸包观测、候选评分和充足力规则，k=8、不判损、不重试。沿用测试种子 8002、手部摩擦系数 1.0，关闭抗扭和滚动，软体按刚体。鸡蛋使用原托座，大饼干使用原方块。
- 主成绩沿用 E 的拿稳标准，便于和已有 59 件开发成绩 2284/2832（80.65%）比较。同步记录同一回合的完整离台情况，不另跑。提起末和随后 120 个控制步均须整件高于桌面、未触碰桌面或支座、至少一根手指末端承力超过 0.05 N，允许换指和倾斜。
- 只启动一次。CPU 选姿和 GPU 仿真并行，按资源自动分配。进度看 `$I/run.log`。中断后保留目录续跑，已完成的物体和选姿不重复。显存不足可等进程结束后用 `HI_CPU=8 HI_GPU=4 bash risk_mvp/run_hundred_i.sh` 续跑。若仅需汇总已完成记录，用 `FRONTEND_HOLDOUT=1 .venv/bin/python -m risk_mvp.frontend.hundred_i report`。
- 如果冻结文件、旧网格或校验有问题，请报告具体原因，不自行替换模型、改代码、减少样本或重新训练。

#### 回传

确认 summary.md 含 39 件和 936 次首抓、各物体拿稳、掉落及未抓到次数。11 件参与过起点策略的早期训练，其余 28 件也参加过历史评测；从同批结果单列，不额外运行。逐次记录、轨迹与模型保留在 5090。失败或停止时仅回传实际进度和错误并填写对应状态，不把部分数据当完整成绩。以下命令用于成功时。

```bash
mkdir -p tmp-latest
cp "$I/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | hundred-I | 完成 | tmp-latest/summary.md | 冻结 E 第五轮，39 件测试物体共 936 次，完整记录在 outputs/risk_mvp/hundred_I。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "hundred-I 冻结 PoseCoder 独立首抓测试摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

### hundred-E（已完成）

从 hundred-C 实际使用的冻结程序继续改进。每轮都用新版训练组全部 60 件，不能只用子集开发。39 件测试物体不参与选版。只跑 E，不单跑原版，不做对照、消融、独立测试组评测、八档采集、ForceBelief 重训或 Full。

#### 启动

在原 5090 仓库用 bash。确认显卡编号和可用显存，保留 hundred-D 本地网格与准备记录。只启动下面这一个入口。程序会校验起点和资产，使用本机已登录的编码 agent。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
E=outputs/risk_mvp/hundred_E
bash risk_mvp/run_hundred_e.sh
```

- 只使用 `gpt-6.3-astra` 和 `ultra`。首轮查看 `$E/rounds/v1/agent.log` 中的实际配置。如果账号或版本不支持，保留错误并回传，不能降级。编码 agent 只编辑本轮副本，外层负责所有仿真。
- 起点为 `tmp-hundred-results/hundred_review/frozen.py.txt`，与 hundred-C 核对哈希。第一轮直接优化，不重复评测原策略。后续从当前最佳程序继续，同时读取上轮和最佳轮的完整反馈。禁止按物体写特例。
- 每版只评首次，k=8，不判损、不重试。两组固定训练种子 61001、61002，每件各 24 个摆放，共 2,880 次。使用新版方块、手部摩擦 1.0 和清单中的物体参数，关闭抗扭及滚动。软体按刚体。新测试组中 11 件曾参与起点策略的历史训练。
- 总拿稳数优先。并列时优先选择零成功物体少、候选全部不可行次数少的版本。至少完成两版以落实一次完整反馈迭代，最多五版。连续两版无改善，或两版之后编码 agent 明确无进一步有效改动时提前结束。只在整轮齐全后选版。
- CPU 选姿与 5090 仿真同时进行。默认按可用显存和 CPU 核数分配并发。两个种子共用场景，分别重置为 24 个环境。每轮计算所有物体的抓姿，观测、摆放和完整 24 个计划完全相同的一批直接复用物理结果。发现过载时，等原进程结束后可用 `HE_GPU=4 HE_CPU=8 bash risk_mvp/run_hundred_e.sh` 从原目录续跑。不要清空记录或并发启动多个入口。
- 进度看 `$E/run.log` 和各轮 `feedback.json`。如中断，保留所有策略、计划与结果，不改代码或减少物体。原命令可续跑，已冻结后再次启动不会跑实验。

#### 回传

确认 `$E/pose.json`、`$E/frozen.py` 和 `$E/summary.md` 齐全。摘要应包括每轮 60 件的成绩、选定版本和改动效果。仅上传摘要和状态，冻结代码、逐次结果、模型调用日志和开发记录留在 5090。下列命令只在成功时使用。若失败或停止，改为填写实际状态与关键错误，不把未完成结果当作完整一轮。

```bash
mkdir -p tmp-latest
cp "$E/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | hundred-E | 完成 | tmp-latest/summary.md | 全部步骤通过，冻结抓姿与完整记录在 outputs/risk_mvp/hundred_E。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "hundred-E 逐轮训练摘要与冻结版本" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

### hundred-D（已完成）

只执行这一项。先在新版 60 件上重新开发 PoseCoder 并冻结，再用该抓姿重新采集、训练 ForceBelief，最后对全部 99 件进行 GentleDexGrasp 端到端评测。禁止沿用旧抓姿、旧训练记录、权重、旧 k 或旧成绩。不要补跑历史任务、独立抓姿评测、基线、消融或重试。

#### 执行

在原 5090 仓库用 bash。核对下方显卡编号是 RTX 5090，使用已有的训练环境、资产缓存和已登录的编码 agent。只启动一个入口。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
D=outputs/risk_mvp/hundred_D
bash risk_mvp/run_gentle99.sh
```

- 分组以 docs/dataset_99_split.json 为准。小饼干训练，大饼干测试，摄像头排除。薯片、大小饼干、粗蛋卷、芝麻面包圈用原 5 cm 方块，鸡蛋保留托座。手部摩擦系数固定 1.0，物体用当前清单值，抗扭和滚动摩擦关闭。软体按刚体仿真。
- 核对并复用 98 件网格和视觉判断，只补石榴。缺原始模型时仅恢复石榴。视觉判断和抓姿开发并行。编码 agent 使用仓库固定模型和 medium，按 AGENT_gentle99.md 从零开发，只看本次训练反馈，不指导特定物体的抓法。开发最多 6 小时，可提前结束。两个开发种子 61001、61002，k=8，不判损。冻结前自动补齐最终版本缺少的训练摆放。
- 冻结抓姿后，60 件 × 24 个摆放 × 8 档共 11,520 次，仅用于训练。种子 61003。每件一次计算 24 个姿态，八档并行。用本次 60 件校准两指、三指防滑系数，ForceBelief 五个成员在 GPU 上并行重训，各 3000 步。
- Full 使用新摆放。训练组种子 7002，共 1,440 次，测试组种子 8002，共 936 次。保留分力器、10% 控制余量和持续力判损，关闭滑移主动加力。只统计首抓。测试组有 11 件参加过旧版训练，单列这 11 件和其余 28 件，仅从相同记录汇总。
- 进度看 `$D/logs/`。仿真默认 4 进程，按空闲显存可调 GD_JOBS 到 1–8。若显存不足，降低 GD_JOBS 或 GD_PACK（每批 8、4、2、1 档），训练并发由 GD_FIT_JOBS 指定。确认原进程结束后用同一命令续跑，保留已完成的物体、力档和成员。不要清空目录、自行改代码或降低样本数。独立工作完成后，如有错误，按实际状态回传。

#### 回传

成功时核对 `$D/summary.md` 包含 99 件共 2,376 次、训练和测试分组、各物体结果。只覆盖一份摘要，权重、冻结程序、轨迹、逐回合结果和日志留在 5090。失败或停止时改为手写任务号、失败步骤、进度和关键错误，状态改为失败或停下。不要用部分数据发完整成绩。下方命令只用于成功时，确认暂存区只有本轮两份文件。

```bash
mkdir -p tmp-latest
cp "$D/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | hundred-D | 完成 | tmp-latest/summary.md | 全部步骤通过，完整记录在 outputs/risk_mvp/hundred_D。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "hundred-D 两组 Full 首抓摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

### hundred-C（已完成）

只评 GentleDexGrasp 的 Full 首抓。29 件测试物体各 24 次，种子 8001。复用 contact-B 已完成的透明水瓶满瓶、半瓶、充电器、鸡蛋 96 次，只新增其余 25 件 600 次。禁止补跑旧组、启动训练组、训练模型、调用 Astra 或增加对照、消融与重试。

- 使用最新清单，排除电脑摄像头。大小饼干复用单片薯片原有 5 cm 固定方块，两件均安排在首批。保留原随机摆放，PoseCoder 和碰撞检测均冻结。鸡蛋使用带托记录。
- 与 contact-B 的方案 A 相同。手部 μ 固定 1.0，物体 μ 沿用清单，关闭抗扭与滚动。冻结抓姿、ForceBelief、固定 k 和 10% 控制余量。开启分力器及持续力判损，关闭滑移主动加力。软体按刚体仿真。
- 只用原 RTX 5090 和已有 hundred 网格缓存。核验原 4 件的协议、逐条结果、模型和引擎版本。若有缺项，先找原文件，不自行重跑。逐件保存轨迹供本机后续分析。

#### 运行

在 5090 原仓库的同一 bash 会话里执行。确认可用显存及显卡编号后设置 CUDA_VISIBLE_DEVICES。默认 4 进程并行，按历史耗时分配任务。显存不足时可减小 --jobs 后在原目录续跑，禁止清空已完成物体。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
set -o pipefail
unset FRONTEND_HOLDOUT FRONTEND_HOLD_K
PY=.venv/bin/python
F=outputs/risk_mvp/hundred_C
mkdir -p "$F"
git rev-parse HEAD | tee -a "$F/revision.txt"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -c 'from risk_mvp.frontend.censor_p import require_5090; print(require_5090())' &&
"$PY" -m pytest -q risk_mvp/tests/test_hundred_c.py 2>&1 | tee "$F/tests.log" &&
"$PY" -u -m risk_mvp.frontend.hundred_c run --jobs 4 2>&1 | tee -a "$F/run.log"
```

各进程日志见 worker_*.log。进度为 96 加上已完成的新物体数乘 24。仅汇总已有记录可用 `"$PY" -m risk_mvp.frontend.hundred_c report`。结果不足不得按全部测试组发布。执行失败时记录错误，不自行改代码。

#### 回传

只覆盖 tmp-latest/summary.md 并追加状态，原始记录、signals.npz 和日志留在 5090。本轮结束后停止。确认 summary.md 包含 29 件、696 次首抓、拿稳率、掉落率、压坏率和未抓到率，单列大小饼干表现。仅在执行成功时使用下方完成说明。若失败或中止，摘要改为失败步骤、已完成数和关键错误，状态按实际情况修改。

```bash
mkdir -p tmp-latest
cp "$F/summary.md" tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | hundred-C | 完成 | tmp-latest/summary.md | 测试组 29 件，复用 96 次，新增 600 次，详情留在 outputs/risk_mvp/hundred_C。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "hundred-C 测试组首抓摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

### hundred-A（已完成）

RTX 5090 仅完成 Full，保留 100 件原始记录。测试 405/720、训练 770/1680、全部 1175/2400。Best k=8 正式评测已取消。

<details><summary>A 历史说明</summary>

**本轮优先拿到完整系统结果。只跑 full 端到端，然后只跑 Best k=8。禁止启动消融、基线、随机选姿和其他施力档位的正式评测。**所有计算均在原 5090 仓库执行，禁止在 Mac 或其他显卡代跑。不要同时启动其他抓取任务。保留本机已有改动和上次输出。

- 固定划分在 `docs/dataset_100_split.json`。旧 52 件全部进入训练。新增 48 件按手机/仿真来源及刚体/软体分层，种子 100，在排序后的手机刚体、手机软体、仿真刚体、仿真软体中依次抽 10、2、4、2 件加入训练。透明瓶和肥皂盒的不同装填状态各自同组，余下 30 件全新测试。禁止按结果换组。
- 使用最新百件表的质量、摩擦和损伤区间。按原流程质量倍率 0.8–1.2，每次判损阈值在区间内按对数均匀取样；摩擦改用清单 mu_used，不再随机覆盖。31 件 FEM 类本轮按刚体近似，单列结果，按持续力判损。鸡蛋立在固定托座，仅转动，不独立横移。单片薯片沿用原支撑。其余布局按原规则。
- 每件正式评价 24 个新摆放，无重试。正式阶段按组串行，训练物体种子 7001，留出物体种子 8001。两项正式评测用相同摆放。抓姿和力控均冻结后再看测试成绩，不根据测试结果调参。失败物体保留在分母里。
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

#### 1. 从 render 继续

100 件静置已全部通过。保留原输出目录和 protocol.json，完成第 0 步后直接启动 render。脚本会先核对旧清单、脚本及网格，保留旧记录并更新协议，不重跑静置。仅全新环境没有 protocol.json 时才需要 prepare。

```bash
if [ ! -f "$A/protocol.json" ]; then hundred_stage prepare || exit 1; fi
hundred_stage render
```

执行者检查 check_1.png 到 check_4.png 的 48 张三视图，每行左到右为正、侧、俯。确认外观正确，无错误占位、裁切或遮挡。通过后执行：

```bash
hundred_stage ask && hundred_stage init
```

原 52 件复用 O 的五级和 S 的材质结构。新增 48 件按原提示词和默认模型各问两次，分别询问等级及结构，不提供尺寸、答案或阈值。可原命令续问，不因标签不理想重问。确认 grades5.json 和 attributes.json 各 100 件。

#### 2. 在 70 件上重新开发 PoseCoder

只在此阶段让编码 agent 优化独立工作副本。沿用 O02 起点，训练阶段也只用 Best k=8。不额外跑原版基线。开发结束时只对选定的最终版本用训练种子 100、101 完成复核，各 1680 次，不判损。已有相同结果不重跑。

```bash
bash risk_mvp/codex_agent.sh --sandbox read-only 'Reply with the single word: ok' > "$A/logs/model_check.log" 2>&1
```

确认模型预检答复为 ok。保留足够时间给两个完整开发种子，编码阶段最多 6 小时。可在没有改进时提前结束。只运行这一次编码任务。

```bash
DEADLINE=$(date -d '+360 minutes' '+%F %H:%M')
timeout 375m bash risk_mvp/codex_agent.sh --sandbox danger-full-access "阅读 risk_mvp/frontend/AGENT_hundred.md，严格按该文件，在 70 件训练物体上改进抓姿。只可改 outputs/risk_mvp/hundred/policy.py，截止本机时间 $DEADLINE。不得查看测试物体或测试成绩，不改跟踪文件，不提交推送。" > "$A/logs/agent.log" 2>&1
```

检查 notes.txt、策略差异和开发日志。只保留经过完整双种子复核的最终版本。已有完整的相同策略、相同种子结果无需重跑。freeze 会核对策略版本及两次完整评价。

```bash
hundred_stage freeze
```

#### 3. 采集与 ForceBelief 重训

```bash
hundred_stage data && hundred_stage fit
```

八档是 ForceBelief 的训练数据采集，保留原设置。只用 70 件训练物体，种子 102，0.25、0.5、1、2、4、8、16、32 N 八档，13,440 次。检查有效接触样本量、无有效接触物体和五个成员各 3000 步。使用五级、材质和结构，先验只用删失观测拟合。重新拟合两指、三指防滑系数。确认 translator.pt、training.json、need.json 和 force.json 已生成。

#### 4. 优先跑完整端到端

```bash
hundred_stage primary
```

只用冻结的最低需求力抓姿和完整 ForceBelief。先跑 full_test（30 件，720 次），再跑 full_train（70 件，1680 次）。沿用 T 的第 20 分位 × 0.9、最高 25 N，使用重拟合的防滑下限和分力器，开启判损，不开滑移收紧。两批结束即写 eval/summary.txt、eval/metrics.csv。先向用户报告此结果，不等待抓姿评测。端到端失败时不进入抓姿评测。

#### 5. 仅补 Best k=8

primary 会自动继续 best_8_test、best_8_train，共 2400 次，不判压坏。脚本核对两阶段的每个摆放及所选抓姿。只报告 Best k=8 的首次拿住率，不做其他档位、方法或差值比较。正式评价共 4800 次。临时故障恢复后原命令续跑，跳过已完成批次。只重建已有汇总用 hundred_stage report，单独汇总 full 不依赖抓姿结果。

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
for group in eval pose data; do
  if [ -d "$A/$group" ]; then
    (cd "$A" && find "$group" -type f \( -name '*.json' -o -name '*.txt' -o -name '*.csv' \) -exec cp --parents {} ../hundred_review/ \;)
  fi
done
echo "$(date -u '+%F %H:%M') | 5090 | hundred-A | 完成 | tmp-hundred-results/hundred_review | 100 件 full 和 Best k=8 首次抓取完成" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
DEST=tmp-hundred-results bash risk_mvp/share.sh "$R"
```

</details>
