# 48 物体扩充：视觉资产整理

2026-12-08。已生成 32 个独立的 GLB 视觉副本，路径 `risk_mvp/assets/expansion_48/visual_v1/`；原始文件保留。此目录被 Git 忽略，不会自动随仓库提交。完整可视化见 [32 个新增物体总览](../docs_figs/dataset_48_appearance_v1.png)。图中每个物体独立放大，数字是模型包围盒（粗蛋卷为沿主轴估计的直径及长度），不能从图中比较大小。

- 纸筒、豆腐、解压球：在原参数化几何基础上添加程序生成纹理／颜色；是视觉近似，不是实物照片或扫描。
- 粗蛋卷：使用先前从奶昔模型拆出的威化卷，沿横截面放大 1.6 倍，主轴长度不变；按主方向估计约直径 16.7 mm、长 93.3 mm。源资产 [Grab3D](https://grab3d.com/models/food/milkshake-glass/) 标 CC0；模型为组合场景中的装饰，分离网格未闭合。
- 薄塑料餐盒：原始约 24 cm 见方，等比缩到 15.24 cm；作为小号 6 英寸餐盒的视觉近似，参照 [Inno-Pak 的 6 英寸餐盒规格](https://www.innopak.com/wp-content/uploads/dlm_uploads/2026/06/inno-pak_catalog_6.10_lores.pdf)。这是更小的物体实例，不是对原实物的测量。
- 木块：原 YCB 外形等比缩至 73×73×145 mm，作为较小木块；已不是原 YCB 实物尺寸。洗护瓶缩至 160 mm 高。其余缺少单位信息的若干 GLB 使用常见日用物体尺寸作暂定尺度；原始实际大小未知，具体真实对应物仍需测量。
- 视觉转换将 GLB 对齐为 Z 轴向上、底部 z=0，以便检查；没有改变已有训练集路径或参数。

## 32 个视觉副本

| 编号 | 物体 | 当前视觉外包围盒（mm） | 外形文件 | 尺寸依据 |
|---|---|---|---|---|
| 01 | 香蕉 | 108.9 × 178.4 × 36.7 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/01/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 02 | 苹果 | 75.5 × 74.9 × 71.9 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/02/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 03 | 橙子 | 72.2 × 74.0 × 71.3 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/03/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 04 | 猕猴桃 | 75.0 × 59.3 × 52.9 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/04/visual.glb) | 参考常见实物的暂定尺寸 |
| 05 | 梨 | 66.5 × 100.5 × 65.7 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/05/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 06 | 番茄 | 80.0 × 76.4 × 69.9 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/06/visual.glb) | 参考常见实物的暂定尺寸 |
| 07 | 茄子 | 213.4 × 77.0 × 76.3 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/07/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 08 | 彩椒 | 85.6 × 90.0 × 66.3 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/08/visual.glb) | 参考常见实物的暂定尺寸 |
| 09 | 薄纸盒 | 74.0 × 29.6 × 116.6 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/09/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 10 | 纸筒 | 50.0 × 50.0 × 100.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/10/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 11 | 空薄塑料瓶 | 51.3 × 51.3 × 200.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/11/visual.glb) | 参考常见实物的暂定尺寸 |
| 12 | 薄塑料餐盒 | 148.1 × 152.4 × 51.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/12/visual.glb) | 缩放到常见 6 英寸餐盒的外宽；视觉形状仍为源模型 |
| 13 | 薄塑料杯 | 90.2 × 90.2 × 100.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/13/visual.glb) | 参考常见实物的暂定尺寸 |
| 14 | 粗蛋卷 | 38.1 × 36.2 × 93.5 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/14/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 15 | 空冰淇淋脆筒 | 63.0 × 63.0 × 100.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/15/visual.glb) | 参考常见实物的暂定尺寸 |
| 16 | 薄壁花盆 | 94.1 × 94.2 × 86.4 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/16/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 17 | 金枪鱼罐头 | 85.6 × 85.5 × 33.5 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/17/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 18 | 小食品盒 | 89.4 × 101.1 × 30.1 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/18/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 19 | 木块 | 73.1 × 72.8 × 145.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/19/visual.glb) | 缩放为约 14.5 cm 的较小木块；不再是原 YCB 实例尺寸 |
| 20 | 塑料机器人玩具 | 69.5 × 45.8 × 79.2 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/20/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 21 | 洗护瓶 | 51.1 × 32.4 × 160.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/21/visual.glb) | 参考常见实物的暂定尺寸 |
| 22 | 金属文具盒 | 231.3 × 99.3 × 34.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/22/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 23 | 马克杯 | 117.0 × 93.1 × 81.3 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/23/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 24 | 笔筒 | 100.0 × 100.0 × 100.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/24/visual.glb) | 参考常见实物的暂定尺寸 |
| 25 | 厨房海绵 | 110.0 × 73.5 × 27.5 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/25/visual.glb) | 参考常见实物的暂定尺寸 |
| 26 | 天然沐浴海绵 | 120.0 × 79.2 × 77.2 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/26/visual.glb) | 按源作者记载的实物约 12 cm |
| 27 | 杯子蛋糕 | 86.3 × 87.2 × 90.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/27/visual.glb) | 参考常见实物的暂定尺寸 |
| 28 | 小毛绒兔 | 80.4 × 90.2 × 130.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/28/visual.glb) | 参考常见实物的暂定尺寸 |
| 29 | 橡胶鸭 | 69.2 × 90.0 × 75.5 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/29/visual.glb) | 参考常见实物的暂定尺寸 |
| 30 | 大果冻 | 85.0 × 84.8 × 53.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/30/visual.glb) | 参考常见实物的暂定尺寸 |
| 31 | 豆腐块 | 80.0 × 70.0 × 45.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/31/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |
| 32 | 软解压球 | 70.0 × 70.0 × 70.0 | [GLB](../risk_mvp/assets/expansion_48/visual_v1/32/visual.glb) | 保留原尺寸；单位未实测的几何原型除外 |

粗蛋卷的包围盒受倾斜影响较大，不是直径；16.7 mm 是沿主轴投影得到的横截面范围。

## Genesis 读取检查

本机 `.venv` 安装 `usd-core==26.11` 后，对餐盒和文具盒的**原始 USD** 使用 `gs.morphs.USD` 在 CPU 上执行了 `add_entity` 与 `scene.build`；也对其转换后的 GLB 用 `gs.morphs.Mesh(..., convexify=True)` 做了相同的场景构建检查。四项均完成，没有抓取实验；更正：虽然脚本未调用 `scene.step()`，Genesis 的 `scene.build()` 内部会执行一次编译预热步进并重置状态。原始 USD 中的关节／碰撞等信息不会因为导出视觉 GLB 自动保留；当前项目 `scene.py` 采用 Mesh 路径，不应将视觉 GLB 误认为原 SimReady 完整物理模型。

原始 USD 检查时 Genesis 提示未安装 `omniverse-kit`、USD baking 不可用，且 restitution 被忽略；餐盒还有质量与几何估计值不一致提示。导入成功不代表纹理完全一致或碰撞、关节、质量及动力学正确；后续物理参数阶段需分别检查。

全部 32 个视觉 GLB 已验证可读取、外包围盒有限、底部 z=0，纸筒、豆腐、解压球纹理已嵌入 GLB。这个检查不判断可抓性或物理真实性。模型处理脚本为 [prepare_expansion_48_visuals.py](../scripts/prepare_expansion_48_visuals.py)，总览图脚本为 [render_expansion_48_visuals.py](../scripts/render_expansion_48_visuals.py)，导入检查脚本为 [check_expansion_48_import.py](../scripts/check_expansion_48_import.py)。四项日志保存在 `visual_v1/verification/`。
