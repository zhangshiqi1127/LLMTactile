# One-shot LLM Code + VLM Force

## 当前任务

### oneshot-A（已同意，仅 XHand 仿真）

只运行这一个端到端对照。直接配对原 hundred-L，不重跑 L，不跑其他方法、消融或真机。

- 使用同一台 RTX 5090、UR7e + XHand 和已有的 98 件物体。先排入 39 件测试物体（种子 8002），再排入 59 件训练物体的新摆放（7003）。每件 24 个摆放，共 2,352 个首抓，不重试，无效抓姿计失败。
- 编码 agent 沿用 K 的 gpt-6.3-astra、ultra。一次生成一份通用程序，立即冻结，不给已有抓姿代码、物体清单或实验反馈。程序只看原带噪点云、测量中心、高度和可选支座边界。不得改写、纠错、重抽或按结果挑版本。
- 视觉沿用 gpt-6-astra、medium。复用原三视图、名称和标称重量，每件只问一次，同时预测两指和三指的各指法向力（单位 N）。按抓姿取对应值，24 个摆放共享。保持原底层接触力跟踪，不使用 ForceBelief、分力器、真实物性、受力下限或滑移主动加力。
- 软体按刚体。沿用 L 分段提起、连续三帧判损及完整离台保持两秒的成功条件。损伤优先。未确认掉落的其他失败不能算作掉落。

#### 启动

在原 5090 的 Bash 中确认设备号、可用显存和原环境。不要占用其他任务的显存预算或终止其他任务。仅执行下列入口，不另行调用模型或生成图像。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
bash risk_mvp/run_oneshot_a.sh
```

使用与 K 相同的客户端及 bwrap。需要保留原三视图、hundred-D 网格、hundred-L 的 protocol.json、prepare.json、plans 和 parts/eval。运行时自动按可用显存分配仿真并发（最多 8），CPU 并行选姿，默认 4 路视觉。资源共享时可调低 OS_GPU、OS_CPU、OS_VLM。

新结果目录为 `outputs/risk_mvp/oneshot_A/`。看 run.log 和各物体 parts 下的 results.json。程序校验原始输入和逐回合配对，完成一件保存一件。中断后同一命令续跑，已保存的代码、力、抓姿和完整结果均复用。仅补汇总用 `bash risk_mvp/run_oneshot_a.sh report`。数据缺失、客户端报错或生成代码不可用时保留原文件和错误，不换模型、不用旧策略补分。

#### 回传

只有运行成功且已核对测试 936、训练 1,416、总计 2,352 个首抓时才复制摘要。报告无损成功、损伤、其他失败、无效计划和成功回合实测平均指力。原有 L 的结果只读。程序、模型回复、图片、逐帧数据和日志保留在 5090，不上传。

```bash
mkdir -p tmp-latest
cp outputs/risk_mvp/oneshot_A/summary.md tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | oneshot-A | 完成 | tmp-latest/summary.md | 单次生成、逐件视觉预测与 2352 个首抓配对全部完成，原始记录留在 5090。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "oneshot-A 首抓对比摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

失败或中止时，不使用上面的成功回传命令。只在共用摘要写明中断步骤、错误和完成数，按实际状态追加记录，再提交这两个文件。
