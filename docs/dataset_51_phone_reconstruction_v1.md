# 51 个物体：手机重建资产接入

当前是**独立离线清单**：在原 43 个物体基础上替换 7 个、新增 8 个，共 51 个；没有改动旧训练入口。

[完整数据与逐字段来源](dataset_51_phone_reconstruction_v1.json)；[原始 43 物体清单](dataset_43_genesis_repaired_v1.md)；[手机资产副本](../risk_mvp/assets/phone_capture_dataset_v1/manifest.json)。新旧版本及被替换的原记录均保留。

按用户确认：橘子替换橙子；金属文具盒替换原金属文具盒；小面包作为新增，原四种面包保留。

| 物体 | 处理 | 类型 | 质量 g | 尺寸 mm | 摩擦先验 | E kPa（来源） | 泊松比先验 | 损伤力 |
|---|---|---|---:|---|---:|---|---:|---|
| [灯泡](../risk_mvp/assets/phone_capture_dataset_v1/bulb/physics.json) | 替换 | 刚体 | 21.05 | 100.0×59.0×59.0 | 0.4 | — | — | 10–60 N（旧经验） |
| [香蕉](../risk_mvp/assets/phone_capture_dataset_v1/banana/physics.json) | 替换 | 软体 | 129.96 | 150.0×77.5×36.0 | 0.58 | 400.00（先验） | 0.4 | 5–20 N（旧经验） |
| [苹果](../risk_mvp/assets/phone_capture_dataset_v1/apple/physics.json) | 替换 | 软体 | 204.80 | 73.5×78.4×70.0 | 0.55 | 446.98（交互估计） | 0.4 | 12–50 N（旧经验） |
| [橘子](../risk_mvp/assets/phone_capture_dataset_v1/orange/physics.json) | 替换 | 软体 | 134.85 | 59.4×58.9×51.1 | 0.65 | 48.48（交互估计） | 0.4 | 10–40 N（旧经验） |
| [猕猴桃](../risk_mvp/assets/phone_capture_dataset_v1/kiwifruit/physics.json) | 替换 | 软体 | 107.58 | 60.0×47.8×41.5 | 0.62 | 200.00（先验） | 0.4 | 5–20 N（旧经验） |
| [金属文具盒](../risk_mvp/assets/phone_capture_dataset_v1/pencil_case/physics.json) | 替换 | 刚体 | 115.88 | 234.0×57.0×26.0 | 0.4 | — | — | 40–120 N（旧经验） |
| [厨房海绵](../risk_mvp/assets/phone_capture_dataset_v1/Sponge/physics.json) | 替换 | 软体 | 4.37 | 100.0×70.0×30.0 | 0.75 | 18.00（先验） | 0.22 | 30–90 N（旧经验） |
| [薯片筒](../risk_mvp/assets/phone_capture_dataset_v1/chip_tube/physics.json) | 新增 | 刚体 | 76.85 | 69.0×69.0×205.0 | 0.48 | — | — | 未提供 |
| [漱口水瓶](../risk_mvp/assets/phone_capture_dataset_v1/Mouthwash/physics.json) | 新增 | 刚体 | 272.75 | 58.0×58.0×125.0 | 0.42 | — | — | 未提供 |
| [袋装饼干](../risk_mvp/assets/phone_capture_dataset_v1/Cookie/physics.json) | 新增 | 软体 | 36.78 | 127.0×80.0×27.0 | 0.45 | 50.00（先验） | 0.3 | 未提供 |
| [咖啡纸盒](../risk_mvp/assets/phone_capture_dataset_v1/Coffee_Box/physics.json) | 新增 | 软体 | 64.53 | 85.0×70.0×125.0 | 0.48 | 36.68（交互估计） | 0.3 | 未提供 |
| [空蛋糕纸托](../risk_mvp/assets/phone_capture_dataset_v1/Cupcake_Box/physics.json) | 新增 | 软体 | 1.95 | 80.0×80.0×47.0 | 0.46 | 20000.00（先验） | 0.3 | 未提供 |
| [软捏捏玩具](../risk_mvp/assets/phone_capture_dataset_v1/Squeeze_toy/physics.json) | 新增 | 软体 | 26.03 | 60.0×57.0×65.0 | 0.7 | 20.00（先验） | 0.3 | 未提供 |
| [单片薯片](../risk_mvp/assets/phone_capture_dataset_v1/Crisps/physics.json) | 新增 | 刚体 | 1.92 | 55.0×49.1×13.0 | 0.48 | — | — | 未提供 |
| [小面包](../risk_mvp/assets/phone_capture_dataset_v1/Mini_bread/physics.json) | 新增 | 软体 | 18.61 | 63.0×50.0×35.0 | 0.65 | 13.06（交互估计） | 0.28 | 未提供 |

## 参数与资产的含义

- 质量按来源包标为实物称重；密度为质量除以重建网格体积。尺寸来自重建结果和物体标注，部分原始尺寸标注为估计。
- 15 个摩擦值和软体泊松比均为视觉先验，**不是 XHand 直接测量**。苹果、橘子、咖啡纸盒和小面包的 E 为交互估计，包含指垫柔顺性和接触假设；其他 6 个软体 E 是先验。
- 来源 Genesis 配置完整保存在每条记录的 `genesis_source_settings` 和各自 `genesis.json` 中。软体的 `friction_mu` 是仿真耦合参数，与表中的参考摩擦含义不同。
- 7 个替换物体暂保留旧物体的损伤力经验区间，已标注未经新实物验证；8 个新物体的损伤力为 **null**，来源包并未提供，不能称为已测量或已确定。
- GLB 视觉模型按来源包为 **Y 向上**，OBJ/PLY 为 **Z 向上**；引擎导入时要处理坐标对齐。物理代理 `smoke.obj` 是简化版本，不等同完整视觉表面。
- 10 个软体均从来源包的 `smoke.obj` 生成了四面体候选，并通过闭合、正体积、表面节点映射及体积一致性静态检查；并非已完成接触或抓取动态验证。
- 包中 `native_check.json` 为无接触、3 步重力检查。单片薯片较小且在实物视频中曾破裂；其刚体模型不会模拟破裂。空蛋糕纸托是薄壳，不是杯子蛋糕，源配置使用较小时间步。
- 猕猴桃和橘子的推算密度均超过 1300 kg/m³，来源包已提示复核质量与网格尺度；本次保留原值而未擅自修改。
- 火龙果仍保留在历史快照而未加入当前清单；蘑菇的软体代理曾在一次复测中接近塌缩，需继续验证。
- 手机资产副本及旧数据资产目录被 Git 忽略，普通提交不会备份它们。
