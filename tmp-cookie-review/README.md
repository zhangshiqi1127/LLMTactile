# 饼干与单片薯片 · 120 次已有首抓

全部使用 [hundred-E v5 冻结策略](frozen.py)，SHA-256 为 `cac266ec9327ac27065fd3981440027bde02c204c80ee58dd1d9be960b3593d9`。原文件逐字节复制，未执行策略、仿真或渲染。以下按原始 first 字段统计，k=8，不判损，不重试。

| 物体 | 记录 | 拿稳 | 从未触及 | 合拢失联 | 提起失联 | 保持失联 |
|---|---|---:|---:|---:|---:|---:|
| 大饼干 | I [8002](h_big_cookie/8002/) | 0/24 | 2 | 0 | 18 | 4 |
| 小饼干 | E v5 [61001](h_small_cookie/61001/) · [61002](h_small_cookie/61002/) | 1/48 | 38 | 3 | 6 | 0 |
| 单片薯片 | E v5 [61001](ph_crisps/61001/) · [61002](ph_crisps/61002/) | 32/48 | 2 | 0 | 13 | 1 |

## 如何定位一个回合

- [trials.csv](trials.csv) 每行一次首抓，按 object、seed、layout 定位。物体目录下每个种子有一个 plans.json 和一个 results.json。按 layout 从 0 开始查 plans 和 picks，再按 records 的 layout 字段匹配。执行细节见 attempts[0]。
- [manifest.csv](manifest.csv) 列出本机原路径、批次 key、实际缓存来源、文件 SHA-256 和结果计数。E 全部从 rounds/v5 取计划，按 key 取缓存。薯片 61001 命中 v3 执行缓存，其他 E 批次命中 v5，保留原始 source。每批的布局、观测摘要和选定计划联合计算的 key 均与执行文件一致。
- picks 的 needs 保存各候选评分，null 表示无有限评分，index 为选中索引。plans 保存选中抓姿，未选中候选的完整位姿、接触点和淘汰过程没有落盘。observed 是摘要，不含点云。

## 坐标与控制指令

[scene.json](scene.json) 汇集原场景配置、网格包围盒、质量、摩擦与 12 个关节的顺序。世界坐标 Z 向上，长度默认 m。三件均使用边长 50 mm、轴对齐的固定方块，中心 (−0.500, −0.1333, 0.225) m。桌面 z=0.200 m，方块顶面 z=0.250 m。方块不随物体的随机平移和偏航一起移动。

- CSV 中 derived_ 列由原始种子和已有配置离线换算。按 harness.rng_for 的 layout 序列还原摆放和质量系数，并核对记录中的旋转角、质量系数及全部 5 个批次 key。初始包围盒中心 XY 为方块中心加布局偏移，Z 为方块顶面加半个物体高度再加 1 mm。这是重置目标，不代表静置后的真实位姿。
- 按 obs、0 的中心测量噪声还原 measured_center。手腕 right_hand_link 的名义对齐目标为测量中心加 offset，预抓目标再加 approach。quat 为世界坐标四元数 [w,x,y,z]。未记录在线下垂补偿后的绝对目标及实际腕姿全程轨迹。腕部偏移方向不能单独证明指尖夹住了悬空边缘。
- hand_open、hand_close 为 12 维关节指令（rad），press 为施力手指。forces_used 是控制器使用的目标法向力（CSV 的 force_target_N），不等同于求解器实际接触力。first_loss 给出首个失联指和阶段，all_touch_s 为空表示没有该时间记录。approach_shift_mm、close_shift_mm 为位移大小，lift_m 为保持末相对合拢末的物体中心高度差。
- 可追溯配置见 [布局与执行](../risk_mvp/frontend/harness.py)、[支座](../risk_mvp/frontend/dataset99.py)、[场景](../risk_mvp/scene.py)、[物体参数](../dataset_release/100/simulation.csv)。E 运行版本 a80e3b99，I 运行版本 1ed77c9b。

## 已保存轨迹和缺失数据

大饼干 [results.json](h_big_cookie/8002/results.json) 的每个 hold_check 含合拢末 close、提起末 start 及 60 Hz 保持两秒的 trace（每次 120 帧，共 2,880 帧）。含物体中心、旋转矩阵、手腕位置、最低点相对桌面的高度、物体与支撑面接触标志和末节承力超过 0.05 N 的手指列表。最低点高于桌面时，仍可能接触方块。support 合并桌面与支座，不区分两者。

小饼干和薯片没有保存逐帧轨迹。三件均未找到对应的原始触觉、实际力值时序、实际关节角时序、进手与提起全过程、逐指接触深度、接触坐标或抓取图片视频。table_N_before_close 仅表示合拢前机器人对支撑面的汇总接触力，不能据此定位哪根手指被方块挡住。现有记录能定位失联阶段，不能单独判明失联的物理原因。CSV 空值表示缺失或不适用。
