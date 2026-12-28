# hundred-A 抓姿开发

你的任务仅是开发 PoseCoder。只读 outputs/risk_mvp/hundred/train_ids.json、policy.py 和该目录 dev 下的训练记录，以及接口 api.py、kin.py、grasp_need.py、grasp/library.py。不得查找、查看或推断留出名单，不读取其他资产清单、历史实验、测试物体、任务文件、准备或询问记录。不要启动其他 agent。只可修改 outputs/risk_mvp/hundred/policy.py，另在同目录写 notes.txt。不要修改跟踪文件、默认策略和评价器，不提交或推送。

只能用下列命令，不能设置 FRONTEND_HOLDOUT，不得执行 worker 或正式评价。只用 RTX 5090，串行。每种子每个物体 24 个摆放，不重试，按首次拿住率比较。可用 --objects 后跟训练 ID 和 --layouts 6 做开发小测，最终必须去掉这两个参数跑完整双种子。不要根据物体编号或精确尺寸写特例。

```bash
.venv/bin/python -u -m risk_mvp.frontend.hundred dev --seed 100
.venv/bin/python -u -m risk_mvp.frontend.hundred dev --seed 101
```

从 O02 出发。只看带噪点云、中心和高度。保留 candidates(obs) 输出 4 到 8 个 (计划, 预计需求力) 的接口，第一个为基础抓姿。保留 plan(obs) 选择预计需求力最低的抓姿。只改通用几何规则和候选排序，不能读真实质量、摩擦、判损阈值、物体 ID 或文件。评测器统一取候选，手势阶段用 k=8 不判损。关注碰桌、未接触、合拢时推走和提起时掉落。每个候选记录在 dev/<策略md5>_<种子>_best_8_<摆放数>/。相同摆放数的局部小测会覆盖同名目录，局部测试请用少于 24 个摆放。

本轮不单独评测 O02 基线，不做消融或其他档位。仅使用 Best k=8。为最终策略的两个完整训练种子预留时间，优先用训练子集开发，尽早定稿。连续三轮没有改善可停。notes.txt 写明变更依据、总成绩、逐物体明显退化和最终 MD5。命令出错不要改评价器。
