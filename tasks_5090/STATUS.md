# 任务状态记录

> 每台机器的 agent 跑完一个任务（成功、失败、中途停下都算）就在**末尾追加一行**。只追加，不改旧行。
> 云端会话和用户看这一页，就知道哪个任务结束了、结果在哪，不用再靠人转述。

## 格式

```
时间(UTC) | 机器 | 任务号 | 状态 | 结果目录 | 一句话
```

- **状态**：只写 `完成`、`失败`、`停下` 或 `改代码`。
  - `失败`：某一步出错，其他步骤照常跑完了。
  - `停下`：任务规则要求停下等用户。
  - `改代码`：用户让你改了代码或任务，不是在跑任务；结果目录写提交号（见 `AGENTS.md`"讨论和改代码"）。
- **一句话**：写出错或停下的那一步；全部顺利就写 `全部步骤通过`。不写结论或分析。

## 怎么追加（在上传结果之前做）

```bash
echo "$(date -u '+%F %H:%M') | 5090 | grasp-AO | 完成 | tmp-grasp-results/frontend_AO | 全部步骤通过" >> tasks_5090/STATUS.md
git add tasks_5090/STATUS.md
```

然后照常运行 `share.sh`。它会把这一行和结果放进同一个提交一起 push。如果不上传结果，就自己提交并 push：

```bash
git commit -m "status: grasp-AO 完成" && git pull --no-rebase --no-edit github main && git push github HEAD:main
```

## 记录

```
时间(UTC) | 机器 | 任务号 | 状态 | 结果目录 | 一句话
```
2026-12-20 11:31 | 5090 | grasp-AO | 完成 | tmp-grasp-results/frontend_AO | 训练集评估中断后重跑通过，已补齐正式结果与薯片专项记录
2026-12-20 12:01 | 5090 | grasp-AP | 完成 | tmp-grasp-results/frontend_AP | 本地冲突按用户指示备份并同步，日志末行改用 tail -n 3 读取，准备和评估检查通过
