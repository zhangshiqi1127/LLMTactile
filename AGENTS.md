# AGENTS.md：所有机器上的 agent 共用的规则

> 每台机器上的 agent 开工前先读这一页。规则只写在这里一处；`CLAUDE.md` 只是指向这里。
> 改规则要用户同意；改完 push 到 main，其他机器 `git pull` 后就生效。

## 项目

LLMTactile。在 Genesis 仿真里用 UR7e 机械臂加 XHand 抓物体，同时做真机实验。

- **PoseCoder**：编码 agent 写出来、然后冻结的抓取程序，只管抓取手势到位。
- **ForceBelief**：信念（CensorBayes / Astra）加分力器（`risk_mvp/allocator.py`），管每根手指用多大的力、会不会压坏。

## 机器分工

| 机器 | 做什么 | 读哪个任务文件 |
|---|---|---|
| 5090 | 仿真：抓取线（PoseCoder）、ForceBelief | `tasks_5090/TASK_grasp.md`、`tasks_5090/TASK_censor.md` |
| 4090 | 待用户指定 | — |
| 4060（接真机） | 真机实验 | `tasks_5090/TASK_real.md` |
| 云端 Claude 会话 | 写任务、分析结果、改代码 | — |

每台机器的 agent 都可以参与讨论、提方案、写任务和改代码，不只是执行任务（见下面"讨论和改代码"）。

5090 上的路径：仓库 `~/Documents/ChatGPT/Shiqi/tactile-genesis`，remote 名 `github`，Python 用 `.venv/bin/python`，抓取线日志放 `outputs/risk_mvp/task_logs_grasp`。

## 任务怎么交接

1. 任务由用户或任何一台机器的 agent 写进 `tasks_5090/TASK_*.md`。**只执行"当前任务"那一节。**"已完成任务"和"暂停的任务"只是记录，不要执行。
2. 每个实验都要用户先同意。不自己加实验，也不加"保险起见"的实验。
3. **执行任务时**，某一步失败不要自己改代码：记下来，继续其他步骤，最后照常上传。（用户另外让你改的除外，见下一节。）
4. **跑完（成功、失败、中途停下都算）后，在 `tasks_5090/STATUS.md` 末尾追加一行**，再上传。格式和命令见那个文件。

## 讨论和改代码

用户直接让某台机器的 agent 讨论方案、写任务或改代码时，照做就行，不需要等云端会话。为了让其他 agent 知道发生了什么：

1. 改之前先 `git pull`，在最新的 main 上改；改完马上提交、push 到 main，不要在本机攒着没推的提交。
2. 在 `tasks_5090/STATUS.md` 末尾追加一行：任务号写 `-`（或相关任务号），状态写 `改代码`，结果目录写提交号，一句话写改了什么、为什么。
3. 新写的任务放进对应 `TASK_*.md` 的"当前任务"；改了规则就同步改这一页。
4. "不能动的东西"一节照样遵守，除非用户明确说可以改；改了也在 STATUS 那一行写明。

## 上传结果

- 5090 默认把完整结果保留在各自的本地实验目录。逐回合数据、轨迹、模型、图片、运行日志和中间文件不随摘要上传。需要复用时先查本地记录。
- 普通实验共用 `tmp-latest/summary.md`，每次只覆盖这一份摘要。写清任务号、对比条件、样本数、关键指标、结论和 5090 本地结果相对路径。并行任务结束后统一汇总，不让多个进程分别覆盖。失败时只写失败步骤和关键错误。
- 重要实验单独保留可追溯的关键结果。只上传支撑结论或后续跨机器复用所需的文件。用户指定上传内容时按用户要求执行。
- 新任务的回传步骤遵循本节，不沿用旧任务中整目录打包的命令。保留 `tasks_5090/STATUS.md` 的追加记录。覆盖摘要不删除 5090 本地原始数据。

普通实验写好摘要后，核对暂存区只包含摘要和本次状态记录，再提交。

```bash
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "更新实验摘要和任务状态"
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

重要结果可用 `risk_mvp/share.sh` 单独传指定文件。注意 `DEST` 会被整个替换，不要指向其他实验的结果目录或 `tmp-latest`。

## 不能动的东西

- 风险模型线的代码不要改：`collect.py`、`collect_data.py`、`multi_data.py`、`train_risk.py`、`censor_bayes.py`、`appearance.py`、`regions.py`、`objects.py`、`scene.py`、`soft_grasp.py`、`damage.py`、`eval_seq.py`、`episode.py`、`allocator.py`。需要改行为时，在自己的脚本里打补丁（monkeypatch）。
- 前端锁定文件：`api.py`、`harness.py`、`eval_stages.py`、`grasp/episode.py`、`grasp/library.py`、`force_ctrl`。`soft_e2e.py` 也只打补丁，不改文件。
- 不要修改 `tasks_5090/TASK_risk.md`。
- **`configs/v1/objaverse_assets/` 不再上传 GitHub**：这个目录不被跟踪，也在 gitignore 里。`git pull` 之后用这一行把它取回本机：

```bash
git ls-files --error-unmatch configs/v1/objaverse_assets >/dev/null 2>&1 || [ -f configs/v1/objaverse_assets/bread_braid/textured.obj ] || { git checkout f3f3b696ed^ -- configs/v1/objaverse_assets && git reset -q -- configs/v1/objaverse_assets; }
```

## 实验约定

- 后续 baseline 和本方法的正式首抓评测，在 60 Hz 下同步记录提起全程的物体最低点相对桌面高度、物体与桌面或支座的接触、五指力和对应帧号。使用 `risk_mvp/baselines/lift_trace.py`，每批的 `lift.npz` 与 `five.npz` 同目录保留在 5090。提起末帧只计一次，保持判据仍用提起末及后续 120 帧。旧回合缺失提起记录时标为未知，不计作零掉落，也不为补记录重跑。

- **PoseCoder 不管力气**（2026-12-20 起）：训练和评价一律用足够的力（`--hold sufficient`，k = 8），**不加 `--damage`**，只报拿住、掉落、没抓到。力的大小和压坏交给 ForceBelief。
- **19 件手机实物中，厨房海绵、小面包、软捏捏玩具、豆腐为软体**（2026-12-21 用户确认，`phone15.PHONE19_SOFT_IDS`）。豆腐尚未分组。原 15 件基准内仍只有前三件软体（`phone15.SOFT_IDS`），以下三件的评估约定只适用于该基准。数据集里标成可变形的其他物体（水果、纸盒等）一律按刚体。
  - 训练 PoseCoder、训练翻译器（CensorBayes）时，这 3 个按刚体仿真。
  - 端到端测试（PoseCoder + ForceBelief 一起评估）时，这 3 个要按软物体（FEM）仿真；还没接上 FEM 的结果，要在表里标"按刚体仿真"。
    - FEM 里这 3 个按形变判定压坏（同 SoftVTBench：d = 100·RMS(对齐后节点位移)/包围盒对角线，全程最大 d > τ 算压坏），不用力阈值。τ 三个都用 10%（用户 2026-12-20 定，`phone15.SOFT_TAU_PCT`）。其他物体（包括薯片、纸托）只按力阈值判。
  - 刚体和软体一起报，软体在表里标出来。
  - 现在这版 FEM 摩擦太弱、判不了压坏（soft-B，2026-12-21），用户决定软物体**先按刚体仿真**，按力阈值判压坏，表里标"按刚体仿真"。FEM 以后再修。
- 手机重建的 15 个物体按 `docs/dataset_phone15_split.json` 划分：12 个训练，3 个测试。看测试物体要设 `FRONTEND_HOLDOUT=1`。
- 编码 agent 一律通过 `bash risk_mvp/codex_agent.sh` 调用，模型和推理强度按任务里写的。

## 写给人看的文字

- 用中文，说人话。
- 写"编码 agent"，不写具体产品名。结果页上不用"前端 / 后端"这种说法。
- 不要把用户的邮箱或个人信息写进仓库，也不要发给外部服务。
- **不要写任何投稿计划**（目标会议名、投稿时间、"投稿""论文主表"之类）：仓库是公开的。提交信息、代码注释、任务文件、结果页、上传的结果都算。

## Git

- 直接在 main 上开发和 push：先 `git pull`（合并，不 rebase），再 push。
- remote 会提示仓库已迁到新地址，push 照样成功，不用管。
