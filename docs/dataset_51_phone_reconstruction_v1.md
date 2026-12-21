# 51 个物体：手机重建资产接入

当前是**独立离线清单**：在原 43 个物体基础上替换 11 个、新增 8 个，共 51 个；原 15 件手机物体的训练和测试划分不变，另 4 件未分组。

[完整数据与逐字段来源](dataset_51_phone_reconstruction_v1.json)；[原始 43 物体清单](dataset_43_genesis_repaired_v1.md)；[完整资产下载和验证](../dataset_release/51/README.md)。被替换的历史记录保存在 replaced_baseline 中。

按用户确认：橘子替换橙子；金属文具盒替换原金属文具盒；小面包作为新增，原四种面包保留。新批次替换陶瓷马克杯、洗护瓶、空冰淇淋脆筒和豆腐块，保留金属马克杯。

| 物体 | 处理 | 类型 | 质量 g | 尺寸 mm | 参考摩擦 | E kPa（来源） | 泊松比先验 | 损伤力 |
|---|---|---|---:|---|---:|---|---:|---|
| [陶瓷马克杯（替代陶瓷茶杯）](../dataset_release/51/phone_mesh/Mug/physics.json) | 替换 | 刚体 | 367.60 | 125.0×77.0×110.0 | 0.35 | — | — | 40–120 N（旧经验） |
| [灯泡](../risk_mvp/assets/phone_capture_dataset_v1/bulb/physics.json) | 替换 | 刚体 | 21.05 | 100.0×59.0×59.0 | 0.4 | — | — | 10–60 N（旧经验） |
| [香蕉](../risk_mvp/assets/phone_capture_dataset_v1/banana/physics.json) | 替换 | 刚体 | 129.96 | 150.0×77.5×36.0 | 0.58 | — | — | 5–20 N（旧经验） |
| [苹果](../risk_mvp/assets/phone_capture_dataset_v1/apple/physics.json) | 替换 | 刚体 | 204.80 | 73.5×78.4×70.0 | 0.55 | — | — | 12–50 N（旧经验） |
| [橘子](../risk_mvp/assets/phone_capture_dataset_v1/orange/physics.json) | 替换 | 刚体 | 134.85 | 59.4×58.9×51.1 | 0.65 | — | — | 10–40 N（旧经验） |
| [猕猴桃](../risk_mvp/assets/phone_capture_dataset_v1/kiwifruit/physics.json) | 替换 | 刚体 | 107.58 | 60.0×47.8×41.5 | 0.62 | — | — | 5–20 N（旧经验） |
| [空冰淇淋脆筒](../dataset_release/51/phone_mesh/icecream_cone/physics.json) | 替换 | 刚体 | 6.00 | 59.0×59.0×75.0 | 0.87 | — | — | 0.5–5 N（旧经验） |
| [洗护瓶](../dataset_release/51/phone_mesh/Shampoo_bottle/physics.json) | 替换 | 刚体 | 96.30 | 79.0×68.0×243.0 | 0.28 | — | — | 15–60 N（旧经验） |
| [金属文具盒](../risk_mvp/assets/phone_capture_dataset_v1/pencil_case/physics.json) | 替换 | 刚体 | 115.88 | 234.0×57.0×26.0 | 0.4 | — | — | 40–120 N（旧经验） |
| [厨房海绵](../risk_mvp/assets/phone_capture_dataset_v1/Sponge/physics.json) | 替换 | 软体 | 4.37 | 100.0×70.0×30.0 | 0.75 | 18.00（先验） | 0.22 | 30–90 N（旧经验） |
| [豆腐块](../dataset_release/51/phone_mesh/tofu/physics.json) | 替换 | 软体 | 66.00 | 69.0×35.0×23.0 | 0.5 | 29.18（交互估计） | 0.4 | 0.5–8 N（旧经验） |
| [薯片筒](../risk_mvp/assets/phone_capture_dataset_v1/chip_tube/physics.json) | 新增 | 刚体 | 76.85 | 69.0×69.0×205.0 | 0.48 | — | — | 未提供 |
| [漱口水瓶](../risk_mvp/assets/phone_capture_dataset_v1/Mouthwash/physics.json) | 新增 | 刚体 | 272.75 | 58.0×58.0×125.0 | 0.42 | — | — | 未提供 |
| [袋装饼干](../risk_mvp/assets/phone_capture_dataset_v1/Cookie/physics.json) | 新增 | 刚体 | 36.78 | 127.0×80.0×27.0 | 0.45 | — | — | 未提供 |
| [咖啡纸盒](../risk_mvp/assets/phone_capture_dataset_v1/Coffee_Box/physics.json) | 新增 | 刚体 | 64.53 | 85.0×70.0×125.0 | 0.48 | — | — | 未提供 |
| [空蛋糕纸托](../risk_mvp/assets/phone_capture_dataset_v1/Cupcake_Box/physics.json) | 新增 | 刚体 | 1.95 | 80.0×80.0×47.0 | 0.46 | — | — | 未提供 |
| [软捏捏玩具](../risk_mvp/assets/phone_capture_dataset_v1/Squeeze_toy/physics.json) | 新增 | 软体 | 26.03 | 60.0×57.0×65.0 | 0.7 | 20.00（先验） | 0.3 | 未提供 |
| [单片薯片](../risk_mvp/assets/phone_capture_dataset_v1/Crisps/physics.json) | 新增 | 刚体 | 1.92 | 55.0×49.1×13.0 | 0.48 | — | — | 未提供 |
| [小面包](../risk_mvp/assets/phone_capture_dataset_v1/Mini_bread/physics.json) | 新增 | 软体 | 18.61 | 63.0×50.0×35.0 | 0.65 | 13.06（交互估计） | 0.28 | 未提供 |

## 参数与资产的含义

- 质量按来源包标为实物称重；密度为质量除以重建网格体积。尺寸来自重建结果和物体标注，部分原始尺寸标注为估计。
- 手机重建的 19 件物体中，15 件按刚体分类，厨房海绵、小面包、软捏捏玩具和豆腐按软体分类。仿真以 [PHONE19_SOFT_IDS](../risk_mvp/frontend/phone15.py) 和清单中的 `representation` 为准。
- 原 15 件的摩擦和泊松比使用先验。新增替换的四件沿用历史参考摩擦，未标定指腹配对。豆腐 E 来自低载按压，ν 沿用假设。小面包的 E 来自早期交互估计，厨房海绵和软捏捏玩具仍用先验。[专项按压估计](phone_press.md) 单独保存，尚未替换清单参数。
- `genesis_source_settings` 和各自的 `genesis.json` 保留采集时的原始配置。改为刚体的物体不再使用其中的 FEM 参数。
- 11 个替换物体暂保留旧物体的损伤力经验区间，已标注未经新实物验证；8 个新物体的损伤力为 **null**，已审阅区间另见 [确认清单](dataset_51_confirmed_v1.json)。
- GLB 视觉模型按来源包为 **Y 向上**，OBJ/PLY 为 **Z 向上**；引擎导入时要处理坐标对齐。前 15 件的 `smoke.obj` 是简化代理，后 4 件的 `surface.obj` 为保留完整几何的封闭表面。
- 保留来源包的 10 份四面体静态检查记录。豆腐另附等体积代理四面体，当前共 4 件软体引用四面体网格。
- 前 15 件的 `native_check.json` 为无接触、3 步重力检查。单片薯片较小且在实物视频中曾破裂；其刚体模型不会模拟破裂。空蛋糕纸托是薄壳，不是杯子蛋糕，源配置使用较小时间步。
- 猕猴桃和橘子的推算密度均超过 1300 kg/m³，来源包已提示复核质量与网格尺度；本次保留原值而未擅自修改。
- 火龙果仍保留在历史快照而未加入当前清单；蘑菇的软体代理曾在一次复测中接近塌缩，需继续验证。
- 4 件新替换实物的 [模型和配置](../dataset_release/51/phone_mesh) 随仓库提供。杯壁厚度和豆腐体积影响推算密度，需复核。
