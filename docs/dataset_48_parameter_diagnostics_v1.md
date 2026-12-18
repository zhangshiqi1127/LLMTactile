# 48 物体独立诊断：姿态、软体和容器

本页记录隔离试验；没有改动旧 16 个物体的模型或训练参数，也没有把新候选接入训练。质量、摩擦与损伤区间仍是候选，力阈值不是实测破坏力。

## 扩展姿态

手掌及其接近方向绕竖直轴旋转，仍使用三指模板，分别搜索 9 个位置和有限力度。一次抓稳要求无提前接触、抬起并在保持阶段满足接触、位移和转角判据。单次找到的姿态不能替代多次随机测试。

| 物体 | 额外搜索 | 抓稳 | 备注 |
|---|---|---:|---|
| 苹果 | 45°，粗搜索 18 条 | 0 | 多条抬起但保持阶段相对位移超限 |
| 苹果 | 45°，在近成功位置附近细搜 27 条 | 4 | 其中 2 条的三指持续力峰值之和低于 12 N 候选下限 |
| 苹果 | 细搜位置、2.5/3 N 重复 18 条 | 4 | 2.5 N 的同两个位置重复抓稳，三指代理约 10.15 N |
| 橙子 | -45°，18 条 | 0 | 部分抬起后位移超限 |
| 香蕉 | 90°，18 条 | 0 | 单一手型的有限搜索，不代表无法抓取 |

苹果结果：[粗搜索](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/apple_yaw45/summary.json)、[细搜索](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/apple_yaw45_refined/summary.json)、[重复](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/apple_yaw45_repeat/summary.json)。三指代理把各手指连续三个 60 Hz 样本的持续力峰值相加，属于粗略保守检查；不同手指的峰值不一定同时发生，也无法判断是否作用于同一损伤区域，不能等同于真实破坏。重复试验使用相同网格和参数，不是随机扰动意义上的鲁棒性验证。

## 蛋糕接触力

原始 9 姿态试验中，食指在闭合阶段连续 3 帧的反推力约为 38.3、46.7、41.9 N；当时中指有接触丢失。新一次相同名义条件的 9 环境试验，食指最高值约 28.0 N，同一时刻伺服力投影结果被截断到 0 N；接触雅可比向量范数约 0.071 m，与该指接触期中位数约 0.073 m 相近，没有证据表明仅由力臂接近零造成。两次运行并非确定性逐帧复现。

当前读数来自关节广义接触冲量、平均接触位置/法线和单点力模型的反推，不是手指真实传感器读数；伺服力投影也受到重力、惯性及投影截断影响，不能直接作为真值。多个接触及指节受力与单点反推不一致是待核查因素，当前无法确定高值的唯一原因，不能据此声称已真实损坏或直接标定损伤力。[新试验原始记录](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/cupcake_force/force_estimator_diagnostics.npz)。

相同位置的单环境复测也出现约 27.6 N 反推峰值；峰值时食指接触法线平均方向一致度约 0.978（1 为完全一致），因此也没有证据表明平均法线相互抵消是主因。单环境结果仍不能说明高值是物理真实还是数值/模型误差。

将单环境控制器的最小按压深度从 0.02 rad 降为 0，所得食指反推峰值约 32.9 N，两次都抓稳。单次对照中此改动没有消除峰值；数值波动与控制/接触耦合尚未分离，不能据此决定最终控制参数。

新增逐物理子步的 SAP 接触对冲量统计：另一次单环境食指峰值时，关节反推约 28.8 N，同一控制周期内指尖接触对法向冲量之和除以周期约 17.2 N（目标 3.5 N）。两种读数口径不同：前者包含关节上的广义接触作用并投影到单点模型，后者只统计末端指节上各接触对的法向分量。反推在此刻偏高，但直接仿真接触量也有明显超调；这仍不是实测力或真实损坏判定。[对照曲线](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/cupcake_direct_impulse/direct_vs_projected_index.png)。

以该仿真接触对冲量作为控制反馈，仅做同位置单次对照：两次均抓稳；食指最大单帧直接读数由 17.21 降至 13.01 N，但连续三帧持续读数的最大值由 10.25 升至 11.36 N。不能仅凭单次比较认定控制已改善；直接读取接触对是仿真内部信息，真机可获得性尚未验证。[反馈对照](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/cupcake_direct_control/summary.json)。

在同一位置用直接接触反馈进一步尝试 1.5 N 和 2 N 目标（拇指目标为两倍）：1.5 N 未抓稳，2 N 抓稳并抬高约 41.8 mm；2 N 条件下三指的最大单帧读数分别约 7.38、8.45、10.92 N，三指各自持续峰值之和约 18.64 N。该和高于蛋糕 2～10 N 候选区间的上限，但不同手指的峰值和受力位置不一定相同，不能据此判定真实损坏或声称安全。[低目标力试验](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/cupcake_direct_low/summary.json)。

[食指估计力、接触对数和力臂曲线](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/cupcake_force/force_diagnostic_env0_index.png)：接触存在反复丢失和恢复；接触对数是一个控制周期中各物理子步的累计，不是接触面积。

## 软体单元

检查 60 Hz 控制时刻的四面体有向体积，负值表示相对参考发生翻转，未覆盖两个控制时刻之间的物理子步。重建原网格后核对单元数和初始参考坐标，再计算四面体质量指标（1 为正四面体，越接近 0 越扁）。[原始质量数据](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/tet_quality.json)。

| 物体 | 已观察到的翻转 | 原网格诊断 |
|---|---|---|
| 天然沐浴海绵 | 一次试验中相邻 4 个单元 | 初始质量约 0.086～0.103，位于最差约 0.7% |
| 解压球 | 原网格两组附近的单元 | 初始质量约 0.067～0.146，位于最差约 1.2%；其中一组贴近底部 |
| 果冻 | 32 截面平滑候选一次试验中 1 个单元 | 重建单元数相同，候选对应单元质量约 0.286；该记录仅有沉降后坐标，不能仅凭编号断言精确重建 |

补查原有数据发现：小毛绒兔的一次试验在逐控制周期采样中没有发现翻转，但最低初始参考体积比约 0.034，当时有两个单元低于 0.1。该试验未抓稳且没有逐物理子步数据；这是数值稳定性风险，尚不能判断原因，也不能代表兔子的真实变形。[原始审计](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_28_retry/tet_volume_ratio_audit.json)。

果冻将物理步长从 1/300 s 减至 1/600 s、其余名义条件保持一致后，3 环境中仍在控制周期 261、3.5 N 目标环境出现 1 个翻转单元，编号仍为 1644，最小体积比分别约 -0.234 和 -0.227；两个试验都没有抓稳。缩短时间步在该条件下没有解决问题。[600 Hz 复测](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/jelly_600hz/tet_volume_ratio_audit.json)。

使用同一外形，允许四面体网格细分边界并将最小二面角目标由 10° 改为 20°：预检中的最差质量由 0.084 升至 0.139，单元数由 10421 增至 18495。[网格质量预检](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/jelly_tet_alternatives.json)。保持 1/300 s 和原来的三个力度条件，逐控制周期复测未采到翻转，但最小体积比仅约 0.041，仍接近单元塌缩，且三个环境均未抓稳；该试验没有覆盖物理子步，不能宣称数值稳定已解决。[细网格复测](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/jelly_refined_tet/tet_volume_ratio_audit.json)。

随后对同条件下最危险的 3.5 N 环境独立重跑，逐个检查全部 1885 个物理步，未采到翻转；最小初始体积比约 0.057，有 27 个物理步存在小于 0.1 的单元。这只覆盖一个环境的一次运行，仍存在近塌缩和抓取失败问题。[物理步检查](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/jelly_refined_substeps/substep_volume_audit.json)。

解压球新增[平滑候选](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/stress_ball_smooth/manifest.json)：外包尺寸仍为 70 mm，体积从约 173.4 cm³ 变成约 184.6 cm³，固定质量 27.5 g 时密度也会变化。三个力度（0.5/1/1.5 N，拇指目标两倍）共 3 环境逐控制周期检查，未采到翻转，最小体积比 0.336；三者均未抓稳，最大压缩应变代理约 0.78，仍需检查大变形下的物理合理性。[复测记录](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/stress_ball_smooth_test/tet_volume_ratio_audit.json)。这不保证所有姿态和物理子步稳定，也不证明 E 已被标定。

天然海绵的[平滑候选](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/sponge_smooth/manifest.json)保持原外包尺寸，体积由 339.015 变为 339.086 cm³；0.5/1/1.5 N 三环境逐控制周期未采到翻转，最小体积比约 0.480，三者均未抓稳。[复测记录](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/sponge_smooth_test/tet_volume_ratio_audit.json)。仍需更多姿态及子步检查。

## 两件容器

餐盒和文具盒的盒盖、盒身作为同一刚体固定，分别处理源 USD 的两部分碰撞网格；这是闭合状态近似，不包含原始铰链、开合、压瘪或破裂。均匀包围盒惯量是占位假设。URDF 目前引用本工作区的绝对网格路径，移动资产时需要改路径。

Genesis 会合并同一组凹网格后再分解。首次导入因此只有 1 个碰撞体，该批结果无效；隔离脚本现在把源部件分组、逐组做凸分解，并检查导入体数。两物体质量与摩擦在每次 reset 后已读回。

| 物体 | 碰撞体 | 中心轴 5 点抽查 | 抓取初筛 |
|---|---:|---|---|
| 餐盒 | 27 | 均在碰撞体外 | 中心 18 条、偏边缘 18 条均未抓稳；中心全部提前接触，边缘无提前接触但未抬起 |
| 文具盒，粗分解 | 13 | 2 点被错误占据 | 该碰撞体不应用于正式验证 |
| 文具盒，细分解 | 48 | 均在碰撞体外 | 偏边缘 18 条均未抓稳，多数提前接触 |
| 文具盒，更细分解 | 105 | 均在碰撞体外 | 暂未做抓取；更多部件仍未消除内部误占 |

[餐盒碰撞抽查](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/container_audit/collision_audit.json) · [文具盒细分解抽查](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/case_audit_detail/collision_audit.json)。随机采样各 2000 个包围盒内的点，再与源网格比较：餐盒约 23.2%、文具盒粗分解约 56.7%、细分解约 26.5%、更细分解约 22.9% 的源空白点被凸碰撞体占据。细薄结构样本较少，此指标不能直接等同于外表面的误差或抓取失败原因；但五点通过不代表碰撞几何已准确，当前都只是粗略候选。[随机点结果](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/compound_point_fidelity.json)。URDF 只用于碰撞诊断，尚未整合原始可视网格。

另外已成功导入各自的两个**非凸**源碰撞网格；每物体 2000 个随机点的导入网格与源网格占据判断均一致。两者各 9 个边缘抓取候选均出现部分接触但没有抓稳；文具盒 9 条均有提前接触。该点检查只验证输入几何，Genesis 的实际接触计算仍可能有近似或数值问题，不能凭它认定动态碰撞可靠，也不能表现可变形薄壁。[餐盒非凸导入](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/container_audit_raw/collision_audit.json) · [文具盒非凸导入](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/case_audit_raw/collision_audit.json) · [抓取结果](../outputs/risk_mvp/dataset48_parameter_diagnostics_v1/container_raw_grasp/summary.json)。

## 后续优先事项

1. 对蛋糕的接触振荡做重复和受控实验，比较目标力、闭合速度、接触反馈与接触持续性；分别记录仿真接触对和实际可测量信号，避免以某次抓稳替代安全验证。
2. 果冻继续检查近塌缩单元、物理子步、网格和时间步敏感性，再搜索姿态；天然海绵与解压球也需要不同姿态和随机扰动的复测。
3. 对容器先检查非凸碰撞在指尖与壁面接触、桌面静置及扰动下是否合理，再针对盒边搜索；仍需决定后续是否值得单独建模盒盖开合与薄壁变形。
4. 苹果候选进行位置、材质摩擦与质量扰动及真机对应物测试；扩大其他物体的抓取方向和手型，不把固定三指模板的失败归因于物体参数。
