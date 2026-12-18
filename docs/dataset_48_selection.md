# 48 物体扩充：32 个新增外形候选

**外观处理更新：**已生成带纹理及尺寸调整的视觉副本，最新结果与 32 个文件路径见 [外观处理记录](dataset_48_visual_preparation.md) 和 [总览图](../docs_figs/dataset_48_appearance_v1.png)。本页表格保留原始候选路径。

2026-12-08。以下是 **32 个新增槽位的暂定选择**，每项均有本机外形文件；不等于仿真资产、可抓性或最终实物已验收。路径位于 `risk_mvp/assets/expansion_48/`，该目录被 Git 忽略。未替换原有 16 个物体或修改采集配置。

物体以用户确认的四大类各新增 8 个组织。大号膨化棒按已讨论的替代建议换为薄壁花盆；软体八项为本轮可审阅方案，必要时按真实可购买性替换。对应机器可读记录为 [dataset_48_selection.json](dataset_48_selection.json)。

预览：[上一轮候选](../docs_figs/asset_screening_v1/07_new_candidates.png)、[本轮下载](../docs_figs/asset_screening_v1/08_expansion_candidates.png)、[拆出的威化卷和果冻](../docs_figs/asset_screening_v1/09_extracted.png)、[原型和沐浴海绵](../docs_figs/asset_screening_v1/10_proxies_and_bath.png)；图片各自缩放，不能比较尺寸。

## 局部易损

| 物体 | 本地文件（相对资产目录） | 来源／许可 | 未完成事项 |
|---|---|---|---|
| 香蕉 | `ycb/011_banana/google_16k/textured.obj` | YCB CC BY 4.0 | 源尺寸已知；压伤参数待建 |
| 苹果 | `ycb/013_apple/google_16k/textured.obj` | YCB CC BY 4.0 | 源尺寸已知；压伤参数待建 |
| 橙子 | `ycb/017_orange/google_16k/textured.obj` | YCB CC BY 4.0 | 源尺寸已知；压伤参数待建 |
| 猕猴桃 | `objaverse/kiwi/source.glb` | Objaverse CC BY | 须标定单位、尺度及易损参数 |
| 梨 | `ycb/016_pear/google_16k/textured.obj` | YCB CC BY 4.0 | 源尺寸已知；压伤参数待建 |
| 番茄 | `objaverse/tomato/source.glb` | Objaverse CC BY | 须标定单位、尺度及易损参数 |
| 茄子 | `grab3d/eggplant/source.glb` | Grab3D CC0 | 风格化，约 21 cm；需验证可抓性 |
| 彩椒 | `objaverse/bell_pepper/derived_isolated.glb` | Objaverse CC BY | 已拆分，需尺度标定和网格检查 |

## 薄壁与脆弱结构

| 物体 | 本地文件（相对资产目录） | 来源／许可 | 未完成事项 |
|---|---|---|---|
| 薄纸盒 | `gso/Crayola_Crayons_24_count/visual_geometry.obj` | GSO/Kubric CC BY-SA 4.0（源清单） | 纸盒视觉，压溃物性及内容物待确认 |
| 纸筒 | `procedural/paper_tube/source.glb` | 项目生成几何 | 几何原型；尺寸假设，屈曲物性未建 |
| 空薄塑料瓶 | `objaverse/water_bottle/source.glb` | Objaverse CC BY | 尺度、空心与屈曲物性待确认 |
| 薄塑料餐盒 | `projectsim/clamshell_food_container/simready_usd/clamshell_food_container.usd` | projectsim CC BY 4.0 | 约 24×24×8 cm，偏大；刚体模型，转换与可抓性待核 |
| 薄塑料杯 | `objaverse/plastic_cup/source.glb` | Objaverse CC BY | 塑料杯外观；薄壁变形待建 |
| 粗蛋卷 | `procedural/wafer_roll_proxy/source.glb` | 项目生成几何 | 100×30 mm 中空几何原型，不是实物扫描；待测量及外观处理 |
| 空冰淇淋脆筒 | `objaverse/sweets_pack/derived_Horn_low_Ice_cream2_0.glb` | Objaverse CC BY | 低多边形拆分模型；尺寸、薄壳和破坏待核 |
| 薄壁花盆 | `gso/Ecoforms_Plant_Pot_GP9_SAND/visual_geometry.obj` | GSO/Kubric CC BY-SA 4.0（源清单） | 替代大号膨化棒；原品塑料，薄壁破坏未建 |

## 坚固物体

| 物体 | 本地文件（相对资产目录） | 来源／许可 | 未完成事项 |
|---|---|---|---|
| 金枪鱼罐头 | `ycb/007_tuna_fish_can/google_16k/textured.obj` | YCB CC BY 4.0 | 高度约 34 mm；需验证可抓性 |
| 小食品盒 | `ycb/009_gelatin_box/google_16k/textured.obj` | YCB CC BY 4.0 | 厚约 30 mm；需验证可抓性 |
| 木块 | `ycb/036_wood_block/google_16k/textured.obj` | YCB CC BY 4.0 | 约 104×104×206 mm；可能偏大 |
| 塑料机器人玩具 | `gso/Great_Dinos_Triceratops_Toy/visual_geometry.obj` | GSO/Kubric CC BY-SA 4.0（源清单） | 外观是机器人；源文件名误为恐龙 |
| 洗护瓶 | `grab3d/shampoo-bottle/source.glb` | Grab3D CC0 | 约 68×43×212 mm；风格化，须验证姿态与质量 |
| 金属文具盒 | `projectsim/hinged_pencil_case/simready_usd/hinged_pencil_case.usd` | projectsim CC BY 4.0 | 约 230×100×30 mm；偏长偏薄，需转格式、验证 |
| 马克杯 | `ycb/025_mug/google_16k/textured.obj` | YCB CC BY 4.0 | 杯把和空腔的碰撞需检查 |
| 笔筒 | `objaverse/pencil_holder/derived_isolated.glb` | Objaverse CC BY | 已从文具组合分离；单位、尺寸待确认 |

## 柔软可压缩

| 物体 | 本地文件（相对资产目录） | 来源／许可 | 未完成事项 |
|---|---|---|---|
| 厨房海绵 | `objaverse/sponge_lowpoly/source.glb` | Objaverse CC BY | 低多边形外观；弹性、质量、损伤需另定 |
| 天然沐浴海绵 | `objaverse/bath_sponge/source.glb` | Objaverse CC0 | 原扫描物约 12 cm；高面数、吸水及软体参数待定 |
| 杯子蛋糕 | `objaverse/cupcake_scan/source.glb` | Objaverse CC BY | 组合食物和纸托；统一软体是近似，尺寸待核 |
| 小毛绒兔 | `objaverse/bunny_plush/source.glb` | Objaverse CC BY | 风格化，尺度待核；填充物非均质 |
| 橡胶鸭 | `objaverse/rubber_duck/source.glb` | Objaverse CC BY | 空心柔性壳；均匀实体 FEM 不等价，须单独建模或替换 |
| 大果冻 | `objaverse/jelly/derived_jelly_body.glb` | Objaverse CC BY | 与盘子分离；外形约 14 cm，非水密，抓取及物性待核 |
| 豆腐块 | `procedural/tofu_block/source.glb` | 项目生成几何 | 80×70×45 mm 几何原型；材质、纹理、损伤与真实尺寸待定 |
| 软解压球 | `procedural/stress_ball/source.glb` | 项目生成几何 | 直径 70 mm 几何原型；柔软材料和表面未校准 |

## 特别注意

- 粗蛋卷目前是自建规则空心圆柱，仅用作粗略几何占位。已另从 Grab3D 的奶昔组合中拆出一根威化卷 `grab3d/milkshake-glass/derived_wafer_partial.glb`，但按其源坐标主方向估算直径约 10 mm、长约 93 mm，偏细且未闭合，不作为已通过的粗蛋卷资产。两者都不是已标定的真实蛋卷。
- 餐盒源模型 24 cm 见方，并不能据此认定 XHand 能抓；塑料餐盒、金属文具盒、木块、茄子都需要按具体抓姿验证。如果不合适，应寻找尺寸合适的对应实物和模型，而不是直接缩小以声称已通过。
- 32 个是外形槽位，不是 32 个可用碰撞／软体仿真模型。纹理、表面网格、碰撞体、体网格、弹性及损坏判据要分别检查。尤其橡胶鸭是空心柔性壳，实体 FEM 只是很粗糙的假设；豆腐、果冻不应默认能像面包一样建模。
- 软体可参考现有 `Objaverse 外观 + SoftVTBench 材料设置 + Genesis FEM` 流程，但糕点参数不是海绵、橡胶或豆腐的实测物性；损坏力阈值是现有代码的设定，应另行设计和校准。
- 原始视觉文件和拆分文件各自保留；来源及哈希见各目录 `metadata.json`，完整文件校验见资产根目录 `SHA256SUMS.txt`。GSO 原始资料与 Kubric 清单许可标注有差异，分发前仍需核实。
