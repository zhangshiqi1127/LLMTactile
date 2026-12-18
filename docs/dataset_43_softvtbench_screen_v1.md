# 43 个物体参数来源与 SoftVTBench 复查

> 用户后来已确认加入塑料碗；最新清单见 [44 个物体](dataset_44_candidates_confirmed_v1.md)。

## 当前 43 个的状态

43 个都有尺寸、质量、摩擦和损伤力**候选值**，其中 9 个软体也都有 E、泊松比和密度候选；这不等于每个值都是同一实物的外部测量值。

- 灯泡 21 g 是用户指定；粗蛋卷和空脆筒的 0.87 是经验摩擦候选。它们有同类资料作参照，但这三个具体数值不是对应物体的外部实测。
- 43 个都没有已确认的 XHand 与当前物体的直接摩擦测量。Squash 是类别级 GelSight 参考，其余还有不同模拟器的材质设定或相似材料的实验。
- 蘑菇的损伤力参考另一研究的压伤实验；其余 42 个损伤区间为经验或跨物体先验。用户已审核大致顺序，不等于完成实物标定。
- 面包／蛋糕借用 SoftVTBench 点心仿真材料，几何不同；毛绒兔用填充物预设，不是表皮测量；豆腐的摩擦借凝胶预设；果冻仿真抓取仍有网格稳定性风险。

[43 个逐项来源表](dataset_43_provenance_review_v1.md)和[机器可读记录](dataset_43_provenance_review_v1.json)列出每个数值及来源类别。

## SoftVTBench 中是否有不同类别

按照[新版论文](https://arxiv.org/html/2608.18701)附录，十个演示对象为 **6 个糕点和 4 个简单软体几何体**；网站称的 50+ 资产也包含其他场景资产和刚柔配对，不能解释为 50 多类不同软体日用品。已有的五个面包／蛋糕是借用其中部分点心材料，但不是对应原资产的几何。其余点心增加外观形状，不足以成为明显不同的日常物体类别。

- 软立方体和软球与现有豆腐、已移除的泡沫块／解压球覆盖接近，本轮不作为新增。
- **软圆柱体**与现有软体形状不同，可列备选。[早期几何作者配置](https://huggingface.co/datasets/Arthur12137/SoftVTBench-archive/resolve/5843875fd50a26eb3e7a7cdcac852383cf0f9b9f/soft-assets/geometry_hq/geometry_hq_v3_manifest.json)列半径 40 mm、高 85 mm、E 135 kPa、ν 0.45、ρ 200 kg/m³、动态摩擦 0.8；如果按理想完整圆柱近似，ρV 约 85.5 g。它是抽象几何而非已确认的日常商品，且最新材料烘焙代码对该类物体写入 1.5 的摩擦设置，不能把两个版本混为一套已验证参数。已有 demo 节点的包围尺寸也不同，尚未确认与这份几何配置一一对应。暂未纳入。
- 官方早期表格还列有若干刚体日用品，包括碗、牛奶纸盒和盘子；有类别并不保证该具体 USD 的材料、质量及摩擦都可靠。直接查看同源上游 LIBERO 模型时，部分对象采用统一密度配置；例如牛奶盒上游来源配置可能对应异常偏小的质量，不能因为 XML 有数就当作可靠匹配。

**归档资产条款：**[当前数据卡](https://huggingface.co/datasets/Arthur12137/SoftVTBench/blob/main/README.md)说明早期 USD 移至归档。[归档卡片](https://huggingface.co/datasets/Arthur12137/SoftVTBench-archive/blob/main/README.md)顶层标注 Apache-2.0，但历史内容明确指出第三方评估与软体资产的许可/再分发尚待逐项确认，并提示暂不下载相关资产目录。本轮依据公开论文、代码及元数据核查，没有下载归档中的 USD 资产本体，也不能把论文中的资产名称当成可直接复用的完整模型。

## 找到的可用同类候选：塑料碗

SoftVTBench 包含碗这一类型；本次取得的是 **[PRL 的另一只塑料碗](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/plastic_bowl)**，不是 SoftVTBench 的黑碗。它为开放碗口和边缘抓取提供新形状。

| 项 | 候选及依据 |
|---|---|
| 尺寸 | 源可视模型实测包围盒 **172 × 172 × 76 mm** |
| 质量 | 源元数据 150 g；源 MuJoCo 模型编译后约 150 g |
| 摩擦 | 源 MuJoCo 碰撞几何设置 0.6；不是 XHand 实测 |
| 模型 | 刚性碗壳；源模型有 146 个几何体，已通过 MuJoCo 编译；Genesis 导入和 XHand 边缘抓取未验证 |
| 损伤 | 暂借洗护瓶经验区间 **15–60 N**，是未审核的虚拟候选，不能视作碗的实测；刚体本身不会模拟弯曲开裂 |
| 许可 | 下载的 PRL 仓库代码附 MIT LICENSE；物体网格的具体来源和再分发条件仍应单独核对 |

[等比例外形图](../docs_figs/dataset_softvtbench_screen_v1/plastic_bowl_vs_xhand.png)；[下载与模型审计](../risk_mvp/assets/expansion_48/prl_bowl_softvt_screen_v1/audit.json)。碗口直径 17.2 cm，虽有边缘可抓，但适抓性需要 XHand 验证。

原 43 个没有改动；为便于审阅，另有 [43＋塑料碗的 44 物体离线候选](dataset_44_candidates_softvt_screen_v1.json)。新增碗的损伤区间尚未由用户确认，旧训练入口未修改。
