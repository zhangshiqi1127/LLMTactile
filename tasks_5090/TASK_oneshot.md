# Astra 直接预测抓取动作

## 当前任务

### action-B（已同意，先核对完整输入，再直接测试 39 件）

只运行下面这个入口。默认先只读核对 hundred-L 的全部 98 件、2,352 个摆放。全部通过后自动进入测试，无需中途确认。核对失败就停止并回报，不补数据、不重问视觉属性、不启动仿真。

```bash
set -euo pipefail
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
bash risk_mvp/run_action_b.sh
```

- 复用本机的 hundred、hundred_D、hundred_L 和原三视图。核对名称、标称重量、三边尺寸、五级易碎判断及置信度、材质结构、网格、支座、实际摆放清单和带噪观测。使用原种子，59 件训练物体只做离线核对。
- 只对原测试 39 件 × 24 个摆放（种子 8002）各请求一次 Astra，共 936 次首抓。每次直接执行四帧腕姿和 12 个手指关节角，保持位置控制。没有重试、候选筛选或触觉调力。禁止启动 action-A、oneshot-A、训练和其他对照。
- 修正旧版角度单位，重置后读回朝向与位置。采用与冻结方法五指复评相同的判据。无效回答、关节越界、腕位不可达都保留在分母。服务中断、输入不符或仿真报错不能计为抓取失败。
- 默认并行 9 个请求，仿真按空闲显存最多并行 8 件，每件 24 个环境。每件凑齐回答立即送仿真。中断时保留本机结果，同一入口续跑会跳过已有回答和完成的物体。单独复核已有成绩可用 `bash risk_mvp/run_action_b.sh report`，不发请求。
- 本地目录为 `outputs/risk_mvp/action_B`，进度看 `run.log`。核对 936 条首抓并从逐帧数据重算后，上传 `summary.md`。保留 28 件未参与早期训练和 11 件参与过早期训练的分组统计。原始回答、点云、轨迹和日志只留 5090。

#### 回传

只有本轮完整成功后才执行下面的回传。中断或失败时只写失败步骤、关键错误和已完成数量，按仓库规则追加真实状态，不上传旧摘要。

```bash
set -euo pipefail
mkdir -p tmp-latest
cp outputs/risk_mvp/action_B/summary.md tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | action-B | 完成 | tmp-latest/summary.md | 98 件输入已核对，39 件 936 次首抓已复核，原始记录在 outputs/risk_mvp/action_B。" >> tasks_5090/STATUS.md
git add -- tmp-latest/summary.md tasks_5090/STATUS.md
git diff --cached --stat
git commit -m "action-B 测试集直接动作首抓摘要" -- tmp-latest/summary.md tasks_5090/STATUS.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

## 已完成任务

### action-A（原始输入，9 次验证已完成）

仅在 RTX 5090 上用 Genesis、UR7e 和 XHand。苹果、咖啡纸盒、固体胶各 3 个摆放，使用原三件验证的训练种子 7001。共 9 个摆放，不重试、不调参、不扩大范围。

- 每个摆放仅请求 Astra 一次，使用原三视图、名称、标称重量和当前带噪点云。模型用仓库的视觉配置 gpt-6-astra、medium。只收数值动作，没有代码生成、候选筛选或手型模板。
- 每次返回接近、预抓、合拢中间、完成夹持共四帧。每帧包含腕部偏移、四元数和全部 12 个手指关节角。机械臂用逆运动学，手指直接按角度插值。最后保持手型，腕部上提 5 cm 并保持 2 秒。
- 全程位置控制，不指定力，不启动触觉力控和滑移调整。五个指端的受力只用于记录与判分，从接近开始连续三个控制采样超阈值判损。此处监测范围与 hundred-L 不同，只验证动作可执行性。
- 格式无效、关节越界、腕位不可达均记录在 9 个摆放中，不让模型重答，不用旧动作补齐。模型服务或仿真环境出错则报告中断，不能当成抓取失败。

#### 启动

在原 5090 的 Bash 中确认显卡编号、空闲显存和已有的 hundred 网格与三视图。只启动下面这一个入口，不启动旧版 oneshot-A。

```bash
set -euo pipefail
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export CUDA_VISIBLE_DEVICES=0
bash risk_mvp/run_action_a.sh
```

9 个请求并发，按可用显存同时执行最多 3 件，每件 3 个环境同批执行。日志在 `outputs/risk_mvp/action_A/run.log`。中断后沿用相同入口和缓存，只继续缺失项。仅重做汇总可用 `bash risk_mvp/run_action_a.sh report`。

#### 回传

完整执行后核对 9 行结果，报告动作有效数、执行到夹持和保持结束的数量、腕部及关节跟踪误差、无损拿稳和损伤数。只上传共用摘要和状态记录，原始回答、点云、动作及逐帧力值保留在 5090。不要上传日志或改写其他任务文件。

```bash
mkdir -p tmp-latest
cp outputs/risk_mvp/action_A/summary.md tmp-latest/summary.md
echo "$(date -u '+%F %H:%M') | 5090 | action-A | 完成 | tmp-latest/summary.md | 三个物体九次直接位置动作验证完成，完整记录在 outputs/risk_mvp/action_A。" >> tasks_5090/STATUS.md
git add -- tasks_5090/STATUS.md tmp-latest/summary.md
git diff --cached --stat
git commit -m "action-A 单次预测位置序列的九个摆放" -- tasks_5090/STATUS.md tmp-latest/summary.md
git pull --no-rebase --no-edit github main && git push github HEAD:main
```

失败或中途停止时不要复制上述成功摘要，只把中断步骤、错误及已完成数写入共用摘要，按实际情况追加状态，再提交这两个文件。不要改代码或重跑已完成物体。

## 暂停的任务

### oneshot-A（旧版，已暂停）

原方案先生成通用抓姿程序，再按物体预测施力。不要启动或续跑旧版，保留已有缓存。历史版本见提交 5d75e766。
