# 从交互记录到可复测的仿真参数

**结论**　先确定一个动作能约束哪些参数，补足独立观测，再把候选放回其他操作验证。当前实现支持 15 件实物的离线复核、受控试次标定和可重复的数值自检。物理量的准确度仍需要独立参考设备验证。代码不启动机械手，不写回训练配置。

## 2026-12-18 实验记录

[15 件物体的报告](../outputs/phone_physics/calibration_v5/index.html) · [闭合量误差表](../outputs/phone_physics/calibration_v5/closure.csv) · [合成自检](../outputs/phone_physics/calibration_v4/index.html)

从 batch_v3 和 contact_v4 对应的原始记录重提取，joint_v3 的事件表与 joint_v2 一致。两种入口产生的复核汇总逐字节相同。橘子单列为验证物体，使用自身拟合组。历史探索已看过这些记录，结果属于回顾性检验。

- 108 个候选起滑窗口中，2 个通过联合筛选，0 个通过指腹轨迹 ±1 帧扰动。36 个筛选后的滑动窗口中有 10 个时序稳定，其中 7 个在曲面法向假设下压缩分量不足 0.5 N。需要独立标定真实法向和时钟，无法由该敏感性检验选出正确法向。
- 8 个可见夹压窗口只涉及 4 件物体，均来自拟合组。即使将全部闭合量计入物体压缩，主轴假设下，改变 ν 所引起的最大预测差异仍不足视觉误差代理量的 30%。此结果限定于现有静态实体模型和观测尺度。
- 下表每件只有 1 组留出。标称版在苹果上的变化约 0.012 mm，证据不足。多情景拟合在 3 件上均未胜过原资产。没有替换原参数。

| 留出闭合量 MAE，毫米 | 视觉先验 | 原资产 | 标称拟合 | 多情景拟合 |
|---|---:|---:|---:|---:|
| 苹果 | 0.923 | 0.813 | 0.801 | 0.937 |
| 香蕉 | 0.850 | 0.850 | 0.961 | 0.961 |
| 橘子 | 5.248 | 1.003 | 3.753 | 2.868 |

## 哪些研究值得借鉴

| 研究与实现 | 观测与验证 | 对本项目的取舍 |
|---|---|---|
| [Yu 等，MIT 推动实验，第 V 节](https://arxiv.org/pdf/1604.04038) · [数据和处理工具](https://mcube.mit.edu/push-dataset/) | 限制物体的运动方式，测腕部平面反力和支撑载荷。分别研究位置、重复、速度和方向的影响 | 桌面动摩擦单独测，限定无明显滚动、加速或转动的滑移段。换接触面须另建一组 |
| [Robotica 指腹滑移实验，第 3 节](https://www.cambridge.org/core/journals/robotica/article/realtime-slip-detection-with-frictionscaled-vibrotactile-feedback-for-robotic-sixthfingerassisted-manipulation/594DC0426FD4D26FECC4D7AA20415F43) · [Drake 摩擦模型](https://drake.mit.edu/doxygen_cxx/group__friction__model.html) | 观察整个接触区开始滑动时的力比。局部滑移、静止承载和整体滑动含义不同 | 增加独立的界面相对位移，检查起滑前峰值与匀速平台。静止最多支持承载下界 |
| [GelSight 夹取估计](https://arxiv.org/html/2406.15304v1) · [代码](https://github.com/GelSight-lab/TactileEstimateModulus) | 利用力、位置、触觉形状和已知指垫参数。Hertz 分支假设物体 ν 为 0.4。硬材料标签来自数据库，部分软材料用硬度换算 | 单次夹取可辅助估计等效柔顺性。标签与真实 E 有误差，不能据此证明能同时辨识 ν |
| [Soft Matter 双向数字图像相关实验](https://pubs.rsc.org/en/content/articlelanding/2013/sm/c3sm50901j) · [近不可压材料的测量误差](https://pubs.rsc.org/en/content/articlehtml/2025/sm/d5sm00535c) | 通过表面纹理或散斑分别测轴向与横向应变，使用可对照的规则试样，检查空间分辨率和误差传播 | 用标距直接测形变。小应变和 ν 接近 0.5 时尤其敏感。以下程序只做小应变筛查 |
| [DiffCal 代码与实验数据](https://github.com/diku-dk/DiffCal) · [DPSI 论文](https://arxiv.org/html/2411.00554v1) | DiffCal 比较仿真深度与实拍深度，覆盖悬垂、扭转和振荡。DPSI 用三维形变约束材料与两种接触摩擦，观察到不同参数可达到接近的验证误差 | 不规则或复合物体按形变预测验收。保留多个候选和扰动范围，避免把最小损失点称为材料真值 |
| [R2W2R 回放](https://github.com/real2worlds2real/real2worlds2real/blob/main/real2sim/docs/physics/replay.md) · [复现流程](https://github.com/real2worlds2real/real2worlds2real/blob/main/real2sim/docs/physics/process_workflow.md) | 分开夹具与支撑面的动静摩擦，检查起始状态、事件与轨迹，分离拟合和留出 | 固定实测质量。上游相机、姿态或接触未通过时，先检验这些环节。只在拟合组上调整模型 |

以上工作提供测量设计和建模思路。本地阈值与实现由本项目设定，尚未获得计量学认证。

## 运行方法

在仓库根目录执行。保留原始记录、标注和先前的批次目录。

```bash
# 直接复核已完成的联合辨识，附带同批次的历史回放结论
./identify_physics calibrate --from-joint outputs/phone_physics/joint_v2 \
  --from-behavior outputs/phone_physics/behavior_v2

# 从已有原生 batch 和手指标定重新提取视频、触觉、静态 FEM 响应
./identify_physics calibrate --from-batch outputs/phone_physics/batch_v3 \
  --from-contact outputs/phone_physics/contact_v4 --with-validation --jobs 4
```

新批次先按[物理流程](../scripts/phone_physics/README.md)运行 batch 和 contact，替换版本号。每次建立新的 `outputs/phone_physics/calibration_vN`，打开命令打印的 `index.html`。保留每件计算记录、输入摘要、代码快照和留出误差表。有 `phone_captures/<目录名>/calibration/trials.json` 时同时处理受控实验。也可只做下节中的单物体标定。

### 怎样读遥操作复核

- 用原始力重算已筛出的窗口，确认零点和事件时刻。比较传感器 Z 轴与触点压力加权的指腹几何法向。后者也可能有偏差。旋转后压缩分量低于 0.5 N 的力比留空。时序测试只偏移指腹运动学投影 ±1 帧，尚未标定相机硬件延迟。
- 静态四面体模型给出同一载荷下的轴向柔度 C 和平均横向应变响应 T。把观测闭合量 d 全分给物体，在每个 ν 下消去 E 与加载力，比较 d × T(ν) / C(ν) 的极差和视觉误差尺度。指腹压缩通常会缩小这个信号。视觉尺度沿用特征跨度代理量，单视角增大 50%。局部表观形变与全局平均有差异，比值只作采集决策参考。
- E 试验固定 ν，在 1 kPa 至 100 MPa 对数网格上拟合。给定真实加载力，以首帧为零预测后续指距变化。标称版只用默认指腹和匹配轴。多情景版在默认设置、两个指腹柔度端点与两根候选轴组合上，最小化相对各情景最佳误差的最大增量。每组接触等权，选完才在留出上比较。触边与跨度过宽可提示模型失配。
- 这些预测以实测力为条件，无法替代从控制指令预测接触力的动力学实验。历史回放标志取自 behavior，未重新仿真整手。原始材料字段与 Genesis 接触组合的区别见[摩擦映射](dataset_48_contact_friction_mapping_v1.md)。

## 受控标定采集卡

```bash
./identify_physics calibrate --init apple
# 填好后把 trials.example.json 另存为 trials.json，与 CSV 放在同一目录
./identify_physics calibrate --trials phone_captures/apple/calibration/trials.json
```

模板仅创建一次，刚体省略弹性。删除未开展的实验组。每次重新放置和加载得到一份 CSV，每个 id 全局唯一，事先标记 fit 或 check。禁止把一次试验切窗后跨组。每一组都要注明接触面、方向、速度和仪器状态。测力与测距误差取自独立标定。只有接触、同步、几何和实验条件均经过核对才将 verified 设为 true。各通道需事先在同一时钟对齐、去零偏、换算单位且无饱和。程序接受同步后的序列，不会从普通视频自动生成标距或真实接触法向。

### 指腹与物体、物体与桌面分别采集

`mode` 分别用 `finger` 与 `support`。CSV 固定表头为 `time_s,normal_N,tangent_N,slip_mm`。

1. 先在已知方向的参考面核对法向、重力补偿、零点、载荷和同步。记录法向角度误差。指腹试验固定被测表面并跟踪界面滑移。桌面试验使用物体相对支撑面的滑移及支撑反力。只有无额外竖向外力、无竖向加速度时，桌面法向力才可按重量近似。
2. 每条记录从静止预载开始，缓慢增加切向载荷，覆盖整体起滑和稳定滑动。使用压缩为正的法向力、正向阻力大小和沿同一运动方向的相对位移。排除滚动、倾覆、拉线伸长和指腹内部剪切。局部滑移不等于整体滑移。
3. 前三点建立位置基线。连续三点位移超过三倍测距误差后，检查此前力比峰值。滑动区间中间一半要求同向、近匀速、力比稳定。保留 ±1 个采样点、法向角误差及力误差的敏感性。无起滑只记录承载需求。换表面、速度或载荷区间另建 setup。

### E 与 ν

`mode` 为 `uniaxial`，CSV 固定表头为 `time_s,force_N,length_mm,width_mm`。采用均匀、近各向同性、可自由横向膨胀的规则试样，记录初始截面积和面积测量误差。使用经尺度与姿态校正的标记或 DIC 中央标距，排除端部约束。载荷由独立测力装置或已校准通道给出。

按单调压缩加载支路，压缩应变取 1 − L/L₀，横向应变取 W/W₀ − 1。对工程应力和横向应变分别拟合相对压缩应变的 Theil–Sen 斜率，得到 E 和 ν。筛查终点压缩 0.5% 以上、全程不超过 5% 的段，并检查噪声、线性和模型范围。靠近不可压极限的 ν 对体积模量尤其敏感，应另做体积或剪切试验核对。

**苹果、橘子、空心盒、薄壳和填充玩具不能直接套用规则试样公式。** 即使有同批材料试样，也要区分材料属性与整件物体的等效响应。整件优先记录多方向的力、位移、横向轮廓与卸载曲线，再用合适的分层、壳或实体模型回放。

### 验收和下一次实验

每个条件默认至少 3 次独立拟合和 2 次独立留出。拟合中位数冻结后，逐次检查最大偏差。默认 μ 相对 15%、E 相对 20%、ν 绝对 0.05，任一失效记录阻止该参数通过。这里只衡量同条件重复性。系统性偏差仍可能跨次一致。输出无自动写回。

优先用同一已知接触面与均匀参考块，独立测得起滑力、稳定阻力、应力与双向应变。检验不同法向载荷、换向、重复放置和新一天采集的误差。完整物体验证需单独保留新动作，包括抓取失败、滑移、按压和释放。比较视觉先验、已交付值、单项标定和联合候选，分别报告参数误差、拒绝率、未见交互的轨迹、触觉和形变误差。按独立实物与试次汇总，避免把重复帧作为样本。

## 数值自检

```bash
.venv/bin/python -m scripts.phone_physics.calibration_demo
# 执行上一步打印的命令
.venv/bin/python -m unittest discover -s scripts/phone_physics -t .
```

生成器构造两类不同摩擦曲线和 384 个四面体的均匀弹性试样，对顶面施加位移、求支反力与横向表面位移，再加小幅噪声。已知输入单独存放在 truth.json。合成结果仅检查实现、单位和分组，不能用于声称真机精度。
