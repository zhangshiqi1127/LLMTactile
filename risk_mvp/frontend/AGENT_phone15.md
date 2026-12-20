# 给编码 agent 的说明：在 12 个手机重建物体上改写抓取程序（任务 AN）

你在一台装有 Genesis 仿真的机器上工作（仓库根目录就是当前目录，Python 用 `.venv/bin/python`）。你的任务是改进**抓取程序**：手怎么靠近物体、手指怎么张开和合拢、哪几根手指施力、手腕放在哪里，以及失败后怎么重试。动作的阶段（靠近 → 下降 → 合拢 → 提起 5 cm → 保持 2 秒）是固定的。

这一轮换了物体：用手机重建的新物体（真实的形状和称过的质量）。上一版程序（`policies/agent_AC.py`）是在另一批 32 个物体上写的，搬到新物体上后，**三分之一的抓取根本没抓起来**，几乎都在扁平物体上撞桌（见下面"已知的事实"）。目标仍然是写出**按形状判断、能用到没见过的物体上**的规则：评价你的主要标准是留出物体（你看不到）上的拿住率。

## 力由评价器给，你只管手放在哪

评价时，每根施力手指的力由评价器按物体的真实质量和摩擦给到"足够拿住"（`--hold sufficient`，默认，k = 8）。所以失败只来自手的位置和姿态：够不到、撞桌子、手指先碰到物体、手指没碰到、合拢或提起时手指脱开。部署时用多大力（既要拿住不滑，又不能压坏）由后面的力模块决定，不归你管。不过，同样能拿住的两个姿态里，需要的力更小的那个更好，例如重物用包裹往往比三指省力。

- 评价不判压坏：只看手势是否到位、能不能拿住。
- **不要在计划里设置 `forces`**，也不要靠调力解决问题；
- 摘要第一行会写明 `hold force sufficient k=…`。

## 你只能改一个文件

- **只改 `risk_mvp/frontend/policy.py`**。可以在这个文件里加任意辅助函数和常量。开始时它和 `policies/agent_AC.py` 一样，你可以在它的基础上改，也可以重写。
- **不要改其他任何文件**，包括 `api.py`、`harness.py`、`eval_stages.py`、`phone15.py`、`x5.py`、`kin.py`、`drop_diag.py`、`policies/` 下的文件、`risk_mvp/grasp/` 下的文件、`docs/`、`dataset_release/` 和测试。评价结束后会检查 git diff，改了其他文件，这次结果作废。
- 不要安装新的包。可以在 `outputs/risk_mvp/frontend/` 下写你自己的分析脚本和临时文件。

## 策略的接口

接口的完整定义见 `risk_mvp/frontend/api.py` 开头的说明。简单说：

- `plan(obs)`：返回第一次尝试的计划；
- `retry(obs, report)`：上一次失败、并且物体没被碰动时会调用它（失败原因是 `ik_unreachable`、`table`、`pre_touch`、`never_touched` 之一，且物体在合拢前和合拢中移动都小于 3 mm），返回新的计划；返回 `None` 表示放弃。每个摆放最多尝试 3 次。

`obs` 里只有带噪声的测量：物体中心、物体表面的点（相对测量中心）、高度。**你不知道是哪个物体**，也不知道摆放角度、摩擦和质量。

计划包含：手型（`pinch` / `tripod` / `wrap`）、手腕相对测量中心的位置、手腕朝向（四元数），以及可选的靠近方向、手指张开幅度 `aperture`（0–1）和自由手指（`hand_open`、`hand_close`、`press`）。

- `aperture`：0 是手型模板原来的张开姿势，1 张到最大；张得越大，合拢阶段越长（1 时多 1 秒）。各手型、各张开幅度下指尖之间的距离见 `outputs/risk_mvp/frontend/aperture/aperture.json`。`api.library_pose(obs, finger_set, yaw, tilt, height)` 可以把抓法库里的一个抓法换算成计划，yaw 和 tilt 可以取任意角度。
- 自由手指：直接给手的 12 个关节（顺序和上下限：`api.HAND_JOINTS`、`api.HAND_LOWER`、`api.HAND_UPPER`）。`hand_open` 是下降时的姿势（代替 `aperture`），`hand_close` 是合拢目标，`press` 是施力的手指（拇指加食指、中指中的一根或两根）。只有施力手指的末节算"碰到"，力也只给它们；无名指、小指只能按位置动。起点：`api.hand_template(手型, aperture)`。

## 运动学检查工具 `kin.py`

`kin.check(obs, plan)` 不进仿真就能检查一个计划：用机器人模型算出手在下降和合拢过程中的位置，和测得的点云（凸包）、桌面比对。

```python
from risk_mvp.frontend import kin
r = kin.check(obs, plan)
r['predicted']                # 'table' / 'pre_touch' / 'never_touched' / 'ok'
r['gap_table_m'], r['gap_object_m'], r['touch'], r['opposition'], r['quality']
```

- 一次检查几十毫秒，可以在 `plan()` 里对一批候选放法打分、挑最好的再执行。每次 `plan()` 的检查总时间最好控制在 1 秒以内。**策略可以 import `kin`**；除此之外策略不能读文件。
- `quality`（施力手指都碰到时才有）：`opposition`、`height_frac`、`height_gap`、`lift_ratio`、`eps`。旧物体上同一物体内 `eps` AUC 0.68、`lift_ratio` 0.64，其余接近 0.5。**新物体上的结果在 `outputs/risk_mvp/frontend_AN/quality/quality.md`（任务开始前用 agent_AC 测好），先读**。它只算施力指尖，包裹抓常被低估，只在同一种抓法的候选之间比较。
- 它是近似：物体不动，下降路径按直线算，不含手臂和法兰，手指碰到就停。上一轮测过它常**漏报撞桌和没碰到**，所以扁平物体上的 `gap_table_m` 要留余量。

## 训练物体

12 个手机重建的物体（包围盒按放稳后的姿态约略，mm，长 × 宽 × 高；质量按称重，评价时每个摆放 ×0.8–1.2）。"可变形"的在这里按刚体仿真，只用形状：

| 物体 | id | 包围盒 | 质量 | 类型 |
|---|---|---|---|---|
| 苹果 | `ph_apple` | 74×78×70 | 205 g | 可变形 |
| 香蕉 | `ph_banana` | 150×78×36 | 130 g | 可变形 |
| 薯片筒 | `ph_chip_tube` | 69×69×205 | 77 g | 刚体 |
| 咖啡纸盒 | `ph_coffee_box` | 85×70×125 | 65 g | 可变形 |
| 袋装饼干 | `ph_cookie` | 127×80×27 | 37 g | 可变形 |
| 单片薯片 | `ph_crisps` | 55×49×13 | 2 g | 刚体 |
| 空蛋糕纸托 | `ph_cupcake_box` | 80×80×47 | 2 g | 可变形 |
| 猕猴桃 | `ph_kiwifruit` | 60×48×41 | 108 g | 可变形 |
| 小面包 | `ph_mini_bread` | 63×50×35 | 19 g | 可变形 |
| 金属文具盒 | `ph_pencil_case` | 234×57×26 | 116 g | 刚体 |
| 厨房海绵 | `ph_sponge` | 100×70×30 | 4 g | 可变形 |
| 软捏捏玩具 | `ph_squeeze_toy` | 60×57×65 | 26 g | 可变形 |

留出物体和训练物体形状相近但不相同。有的物体可能超出这只手的能力（单片薯片只有 13 mm 高），拿不住就记下来，不要在一个物体上耗太久。

## 循环

1. 跑评价。**所有评价都通过 `risk_mvp/frontend/phone15.py dev --` 运行**（它把这 12 个物体作为 `--split train` 装进评价器；直接用 `eval_stages.py` 或 `x5.py` 看到的是别的物体）：

   ```bash
   .venv/bin/python risk_mvp/frontend/phone15.py dev -- run --policy risk_mvp/frontend/policy.py --split train --layouts 12 --out outputs/risk_mvp/frontend/dev/runNN
   ```

   - 快速迭代用每个物体 12 个摆放；**确认**用默认的 24 个摆放。只看几个物体时加 `--objects ph_banana ph_cookie`。
   - 默认种子是 0；确认时再跑 `--seed 1`。
   - 开始前先读已经跑好的两个基线（种子 0、24 个摆放）：固定模板 `outputs/risk_mvp/frontend/dev/run00_template`，上一版程序 `outputs/risk_mvp/frontend/dev/run00_agent_AC`。

   **想知道为什么掉**，用诊断工具（只看第一次尝试；只能用训练物体，种子 0 或 1）：
   ```bash
   .venv/bin/python risk_mvp/frontend/phone15.py diag -- run --policy risk_mvp/frontend/policy.py --seed 0 --objects ph_kiwifruit ph_chip_tube --out outputs/risk_mvp/frontend/dev/diagNN
   .venv/bin/python risk_mvp/frontend/phone15.py diag -- report --out outputs/risk_mvp/frontend/dev/diagNN/report a=outputs/risk_mvp/frontend/dev/diagNN
   ```
   每次抓取给出：合拢结束时每根施力手指碰在物体哪里和法向、几根手指是否相对，抬起后物体相对手腕转了多少、移了多少、哪根手指先脱开，以及原因分类（`rotated` 转出、`slid` 滑出、`force_short` 指尖没压到目标力、`other`）。
2. 读摘要和 `results.json`：哪个阶段通过率最低（够到物体 → 施力的手指都碰到 → 提起后拿住）、最常见的失败原因、出在哪些物体上。`results.json` 里有每次尝试的计划和结果。
3. 针对这个原因改 `policy.py`，再跑。
4. **确认一个改动**：在种子 0 和种子 1 上各跑一次完整评价（24 个摆放），两个种子上都变好才保留。
5. 每轮在 `outputs/risk_mvp/frontend/agent_notes.md` 末尾追加一行：第几轮、改了什么、为什么、拿住率（和首次尝试拿住率）、用的种子和摆放数。

## 防止过拟合（最重要）

只有 12 个训练物体，很容易写出"认出某个物体"的规则。请遵守：

1. **规则只能依赖形状特征**：尺寸、高宽比、截面是否接近圆、是否扁平等，不要用只为一个物体调出来的阈值。
2. **每条特殊规则至少覆盖两个训练物体**。对每个分支（`if` 条件），在种子 0 的观测上统计它在哪些训练物体上触发。观测已经离线导出好了（种子 0、24 个摆放，不跑抓取）：`outputs/risk_mvp/frontend/obs_train_seed0.pkl`，`obs[物体]` 是各摆放第一次尝试的 `obs`，和评价时完全相同（自己重导用 `phone15.py dev -- obs --out ...`）。只在一个训练物体上触发的分支等于认出了这个物体：要么放宽条件，让它覆盖同类形状，要么去掉。笔记最后列出每个分支和它触发的物体。
3. **单个物体不能明显变差**：保留的版本里，任何一个训练物体的拿住率都不能比固定模板和上一版程序（`run00_agent_AC`）中较好的那个（同一种子）低 15 个百分点以上。

## 规则

- **不要跑留出物体**，也不要试图找出留出物体是哪些：不要设置 `FRONTEND_HOLDOUT`，不要读 `docs/dataset_phone15_split.json`、`dataset_release/` 下的清单和 `phone15.py` 里的划分。`phone15.py dev` 只给你训练物体。
- 不要用种子 0、1 以外的种子（任务脚本用别的种子做最后评价）。
- 不要改 `--hold` 和 `--hold-k`，也不要改环境变量 `FRONTEND_HOLD_K`（任务脚本设为 8）；不要加 `--damage`。
- 策略不能读文件（`kin` 读机器人模型除外）、不能联网、不能调用大模型，只能根据 `obs` 和 `report` 计算。
- 不要利用仿真的漏洞（比如让手穿进物体）。不确定的话，在笔记里写明。
- 时间到了就停（截止时间写在给你的指令里）。停之前确保 `policy.py` 是你**在两个种子上验证过的最好版本**，并且用种子 0 跑过一次完整评价，结果放在 `outputs/risk_mvp/frontend/dev/final`。
- 在 `agent_notes.md` 末尾写一段总结：最终的策略做了什么（几句话概括规则）、每个分支触发的训练物体、还没解决的问题。

## 参考：已知的事实

- **仿真里每个物体都按凸包算碰撞**：纸盒、纸托都是实心块。物体都已转到放稳的姿态（苹果、猕猴桃、软捏捏玩具原来会滚，已经换成放稳后的朝向）。
- 指尖之间最大的距离（拇指—食指）：张开 0 时约 149 mm，张开 1 时约 172 mm。
- **上一版程序（agent_AC）在这 12 个物体上的结果**（另一种子，每个 24 个摆放，力由分力器给，不是这里的 k = 8，只作参考；k = 8 的基线看 `run00_agent_AC`）：

| 物体 | 结果（24 次） |
|---|---|
| 咖啡纸盒 | 拿住 24 |
| 软捏捏玩具 | 拿住 21，举着时掉 3 |
| 厨房海绵 | 拿住 21，其余各 1 |
| 苹果 | 拿住 18，合拢时掉 4 |
| 小面包 | 拿住 13，**撞桌 6**，掉 5 |
| 薯片筒 | 拿住 11，**举着时掉 10**（多是一根手指滑开、物体还在手里），合拢前碰到 3 |
| 猕猴桃 | 拿住 11，**抬起时掉 12** |
| 空蛋糕纸托 | 拿住 4，压坏 15（力的问题，不归你），掉 5 |
| 袋装饼干 | **撞桌 21** |
| 单片薯片 | **撞桌 18**，没碰到 6 |
| 香蕉 | **撞桌 15**，没碰到 7 |
| 金属文具盒 | **撞桌 24** |

- 最大的问题是**扁平物体撞桌**（文具盒 26 mm、饼干 27 mm、香蕉 36 mm、薯片 13 mm 高）：手指伸不到物体下半部就先碰到桌面。很多"没碰到"的失败里物体已被推动超过 3 mm，按规则不能重试；想用重试，就要让失败发生在物体被推动之前。
- 上一版程序的规则（从旧物体学来）：包围盒和圆截面估计中心；细长截面沿窄轴包裹；扁平物体倾斜包裹、向内移；高细物体抬高并向内；宽而不扁的物体浅包裹并张开；宽扁物体四指伸直张开、用 `kin.check` 挑手腕姿态；首抓 `eps`、`lift_ratio` 都低时在原计划周围试 7 个平移（±10 mm）。
- 每个物体 24 个摆放，拿住率的随机误差约 ±10 个百分点；12 个物体合计（288 个）约 ±3。
