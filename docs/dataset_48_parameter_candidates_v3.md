# 48 个物体：独立参数候选 v3（待审阅）

本表针对 [v2 草案](dataset_48_parameter_candidates_v2.md) 补漏并逐项标明证据匹配度。它是**静态审阅材料，不是可执行仿真配置**；没有改旧 16 个物体、已训练模型及现有测试，也没有跑抓取实验。所有范围端点都不是该实例的实测统计区间。

等级含义（针对资料与当前对象／场景的接近程度，不代表端点准确率）：**A** 同款标称或相应标准；**B** 同类样本或材料、接触条件近似；**C** 经验估计、弱类比或实验判据不同；**NA** 当前模型没有设置或不适用整体 E。即便是 A、B 也必须核对尺寸、样品、表面、求解器，不能称为实测 XHand 值。

**核对结果**：桃子质量补上遗漏来源，当前约 62 mm 模型单列 105–165 g 的初步假设；122–231 g 的资料包含多种尺寸，不能直接作为固定模型质量。苹果、猕猴桃、梨补上整果质量参考。纸杯质量补入宽 75 mm、重 3.6 g 的 DeliGrasp 样本，候选改为 3–15 g。脆筒首次开裂阈值改为待定，旧 0.5–6 N 保留为历史假设；文献 8.28–21.66 N 是另一工况的压缩峰值，并未证明首次破裂阈值。

面包另列面包块 E=8–18 kPa 的文献参考，v2 旧仿真设定暂保留在表内：二者加载几何、表皮和材料均可能不同，**不应当将其中一组直接当作另一组的标定结果**。鹅蛋的平板短轴／长轴破裂平均力约 74／105 N，仅能作为不同接触条件下的背景。

摩擦是一项指腹—物体接触对的有效系数草案；真实硅胶实验、静摩擦和动摩擦均不是 XHand 实测。F 是单接触区域法向力的合成判据，旧面包使用拇指力的实现不相同；除脆筒外 F 暂保留 v2 探索范围，所有范围都未经验证。别把坚固物体的假设阈值误当作实际破坏力或强制造损坏。

尺寸是模型轴对齐包围盒，当前基准尺度 1.0；质量与体积、材质、空满状态应联合设定。果冻与豆腐依赖当前 FEM 体网格体积。果冻体网格体积约 66.17 cm³，仅为视觉包围盒体积约 381.8 cm³ 的 17.3%；是否完整代表果冻内部尚未确认，因此质量候选暂缓使用。

| 物体 | 模型尺寸 mm | 质量 g | 接触摩擦 μ | 杨氏模量 E kPa | 损伤力 F N |
|---|---|---|---|---|---|
| 草莓 | 45.22×45.29×45.68 | 12–35 B（[strawberry](#strawberry)） | 0.45–1.0 C（无匹配链接） | 15–80 B（[food_modulus](#food_modulus)） | 3–12 B（[strawberry_damage](#strawberry_damage)） |
| 桃子 | 62.12×62.63×58.64 | 105–165 B（[fruit_individual](#fruit_individual)、[peach_mass](#peach_mass)） | 0.4–1.4 B（[peach_silicone](#peach_silicone)） | 40–300 B（[fruit_modulus](#fruit_modulus)） | 4–20 C（[fruit_modulus](#fruit_modulus)） |
| 柠檬 | 60.59×59.3×53.02 | 60–130 C（[fruit_bg](#fruit_bg)） | 0.4–0.9 C（无匹配链接） | 150–1200 C（无匹配链接） | 10–40 C（无匹配链接） |
| 李子 | 57.19×54.94×53.04 | 40–85 C（[fruit_bg](#fruit_bg)） | 0.3–0.8 C（无匹配链接） | 40–300 C（无匹配链接） | 4–20 C（无匹配链接） |
| 纸杯 | 68.5×68.5×82.0 | 3–15 B（[cup_spec](#cup_spec)、[paper_deli](#paper_deli)） | 0.4–0.9 B（[silicone_friction](#silicone_friction)） | 待定 NA（无匹配链接） | 1–8 C（无匹配链接） |
| 玻璃杯 | 56.05×56.05×100.0 | 90–220 B（[glass_spec](#glass_spec)、[glass_spec_2](#glass_spec_2)） | 0.25–0.75 B（[silicone_glass](#silicone_glass)） | 待定 NA（无匹配链接） | 8–40 C（无匹配链接） |
| 陶瓷茶杯 | 95.13×77.98×65.0 | 100–220 B（[tea_spec](#tea_spec)） | 0.25–0.75 C（无匹配链接） | 待定 NA（无匹配链接） | 10–60 C（无匹配链接） |
| 灯泡 | 65.91×65.91×110.0 | 20–50 B（[bulb_size](#bulb_size)、[bulb_mass](#bulb_mass)） | 0.25–0.75 C（无匹配链接） | 待定 NA（无匹配链接） | 3–20 C（无匹配链接） |
| 网球 | 66.98×67.03×66.46 | 55–60 A（[itf](#itf)、[ycb](#ycb)） | 0.55–1.1 C（无匹配链接） | 待定 NA（无匹配链接） | 30–100 C（无匹配链接） |
| 泡沫块 | 52.56×77.87×51.19 | 20–50 B（[ycb](#ycb)） | 0.5–1.1 C（无匹配链接） | 20–100 C（无匹配链接） | 20–80 C（无匹配链接） |
| 番茄汤罐头 | 67.91×67.74×101.86 | 320–380 A（[ycb](#ycb)） | 0.25–0.75 B（[silicone_friction](#silicone_friction)） | 待定 NA（无匹配链接） | 30–120 C（无匹配链接） |
| 鹅蛋（横放） | 55.53×76.95×55.66 | 120–220 B（[goose_egg](#goose_egg)、[goose_specific](#goose_specific)） | 0.3–0.8 C（无匹配链接） | 待定 NA（无匹配链接） | 20–100 B（[goose_break](#goose_break)） |
| 肉桂卷 | 70.0×69.69×46.21 | 20–35 B（[cinnamon](#cinnamon)） | 0.5–1.0 C（无匹配链接） | 40–100 B（[softvt](#softvt)、[bread_modulus](#bread_modulus)、[bread_crumb](#bread_crumb)） | 3–12 C（无匹配链接） |
| 编织面包 | 90.0×53.43×31.82 | 18–35 C（无匹配链接） | 0.5–1.0 C（无匹配链接） | 50–120 B（[softvt](#softvt)、[bread_modulus](#bread_modulus)、[bread_crumb](#bread_crumb)） | 3–14 C（无匹配链接） |
| 凯撒面包 | 70.0×68.08×33.99 | 25–45 B（[kaiser](#kaiser)、[bread_catalog](#bread_catalog)） | 0.5–1.0 C（无匹配链接） | 100–250 B（[softvt](#softvt)、[bread_modulus](#bread_modulus)、[bread_crumb](#bread_crumb)） | 4–20 C（无匹配链接） |
| 芝麻面包圈 | 66.72×75.0×21.34 | 15–30 C（无匹配链接） | 0.5–1.0 C（无匹配链接） | 70–170 B（[softvt](#softvt)、[bread_modulus](#bread_modulus)、[bread_crumb](#bread_crumb)） | 3–16 C（无匹配链接） |
| 香蕉 | 108.94×178.45×36.74 | 100–180 B（[banana](#banana)） | 0.35–0.85 C（无匹配链接） | 50–350 C（无匹配链接） | 5–25 C（无匹配链接） |
| 苹果 | 75.45×74.87×71.89 | 130–240 B（[fruit_bg](#fruit_bg)、[fruit_individual](#fruit_individual)） | 0.35–1.0 B（[apple_silicone](#apple_silicone)） | 150–1500 B（[fruit_modulus](#fruit_modulus)） | 12–55 C（[fruit_modulus](#fruit_modulus)） |
| 橙子 | 72.16×73.99×71.35 | 100–210 C（[fruit_bg](#fruit_bg)） | 0.4–1.0 C（无匹配链接） | 120–1000 C（无匹配链接） | 12–50 C（无匹配链接） |
| 猕猴桃 | 75.0×59.28×52.9 | 70–115 B（[fruit_bg](#fruit_bg)、[fruit_individual](#fruit_individual)、[kiwi_size](#kiwi_size)） | 0.35–0.95 C（无匹配链接） | 40–800 B（[fruit_modulus](#fruit_modulus)） | 5–25 C（[fruit_modulus](#fruit_modulus)） |
| 梨 | 66.55×100.46×65.66 | 100–210 B（[fruit_bg](#fruit_bg)、[fruit_individual](#fruit_individual)） | 0.35–0.95 C（无匹配链接） | 80–700 B（[fruit_modulus](#fruit_modulus)） | 8–40 C（[fruit_modulus](#fruit_modulus)） |
| 番茄 | 80.0×76.44×69.88 | 100–210 C（[veg_bg](#veg_bg)） | 0.3–1.5 B（[tomato_silicone](#tomato_silicone)） | 80–600 B（[food_modulus](#food_modulus)） | 5–25 C（[tomato_silicone](#tomato_silicone)） |
| 茄子 | 213.4×77.01×76.33 | 150–380 C（[eggplant](#eggplant)） | 0.3–0.8 C（无匹配链接） | 80–600 C（无匹配链接） | 8–40 C（无匹配链接） |
| 彩椒 | 85.62×90.0×66.35 | 90–190 C（[veg_bg](#veg_bg)） | 0.3–0.85 C（无匹配链接） | 80–400 B（[food_modulus](#food_modulus)） | 7–35 C（无匹配链接） |
| 薄纸盒 | 74.02×29.61×116.6 | 8–35 C（无匹配链接） | 0.4–0.9 B（[silicone_friction](#silicone_friction)） | 待定 NA（无匹配链接） | 2–15 C（无匹配链接） |
| 纸筒 | 50.0×50.0×100.0 | 8–30 C（无匹配链接） | 0.4–0.95 B（[silicone_friction](#silicone_friction)） | 待定 NA（无匹配链接） | 3–20 C（无匹配链接） |
| 空薄塑料瓶 | 51.28×51.28×200.0 | 10–35 B（[pet_spec](#pet_spec)） | 0.3–0.8 C（无匹配链接） | 待定 NA（无匹配链接） | 2–12 C（无匹配链接） |
| 薄塑料餐盒 | 148.05×152.4×51.01 | 15–45 C（[container_case](#container_case)） | 0.3–0.8 C（[silicone_glass](#silicone_glass)） | 待定 NA（无匹配链接） | 3–18 C（无匹配链接） |
| 薄塑料杯 | 90.18×90.18×100.0 | 5–18 B（[plastic_cup](#plastic_cup)） | 0.3–0.8 C（无匹配链接） | 待定 NA（无匹配链接） | 1–8 C（无匹配链接） |
| 粗蛋卷 | 38.15×36.24×93.49 | 2.5–12 B（[wafer_spec](#wafer_spec)） | 0.4–0.9 C（无匹配链接） | 待定 NA（无匹配链接） | 0.5–5 C（无匹配链接） |
| 空冰淇淋脆筒 | 62.97×62.97×100.0 | 4–18 B（[wafer_spec](#wafer_spec)） | 0.4–0.95 C（无匹配链接） | 待定 NA（无匹配链接） | 待定 C（[cone_force](#cone_force)） |
| 薄壁花盆 | 94.11×94.21×86.44 | 20–80 B（[pot_spec](#pot_spec)） | 0.35–0.85 C（无匹配链接） | 待定 NA（无匹配链接） | 4–25 C（无匹配链接） |
| 金枪鱼罐头 | 85.56×85.54×33.54 | 140–210 A（[ycb](#ycb)） | 0.25–0.75 B（[silicone_friction](#silicone_friction)） | 待定 NA（无匹配链接） | 30–120 C（无匹配链接） |
| 小食品盒 | 89.4×101.11×30.07 | 60–130 A（[ycb](#ycb)） | 0.4–0.9 C（无匹配链接） | 待定 NA（无匹配链接） | 10–45 C（无匹配链接） |
| 木块 | 73.14×72.83×145.0 | 250–650 B（[wood_density](#wood_density)） | 0.4–1.0 B（[silicone_friction](#silicone_friction)） | 待定 NA（无匹配链接） | 30–120 C（无匹配链接） |
| 塑料机器人玩具 | 69.47×45.81×79.18 | 30–120 C（无匹配链接） | 0.3–0.9 C（无匹配链接） | 待定 NA（无匹配链接） | 20–80 C（无匹配链接） |
| 洗护瓶 | 51.07×32.4×160.0 | 100–250 C（[bottle](#bottle)） | 0.3–0.85 C（无匹配链接） | 待定 NA（无匹配链接） | 15–70 C（无匹配链接） |
| 金属文具盒 | 231.3×99.3×34.0 | 80–250 C（无匹配链接） | 0.25–0.8 B（[silicone_friction](#silicone_friction)） | 待定 NA（无匹配链接） | 25–100 C（无匹配链接） |
| 马克杯 | 116.98×93.13×81.3 | 100–200 A（[ycb](#ycb)） | 0.25–0.8 B（[silicone_friction](#silicone_friction)） | 待定 NA（无匹配链接） | 20–100 C（无匹配链接） |
| 笔筒 | 100.0×100.0×100.0 | 35–180 B（[pencil_holder](#pencil_holder)） | 0.3–0.85 C（无匹配链接） | 待定 NA（无匹配链接） | 15–70 C（无匹配链接） |
| 厨房海绵 | 110.0×73.53×27.5 | 4–20 B（[sponge_spec](#sponge_spec)） | 0.5–1.2 C（无匹配链接） | 15–80 B（[foam_modulus](#foam_modulus)） | 10–45 C（无匹配链接） |
| 天然沐浴海绵 | 120.0×79.21×77.22 | 8–35 C（无匹配链接） | 0.55–1.2 C（无匹配链接） | 10–80 C（[foam_modulus](#foam_modulus)） | 8–40 C（无匹配链接） |
| 杯子蛋糕 | 86.33×87.16×90.0 | 45–100 C（[cake](#cake)） | 0.5–1.0 C（无匹配链接） | 15–70 C（无匹配链接） | 2–12 C（无匹配链接） |
| 小毛绒兔 | 80.43×90.25×130.0 | 20–70 B（[plush](#plush)） | 0.5–1.1 C（无匹配链接） | 10–100 C（无匹配链接） | 15–60 C（无匹配链接） |
| 橡胶鸭 | 69.19×90.0×75.52 | 25–65 B（[duck_spec](#duck_spec)） | 0.45–1.1 C（无匹配链接） | 30–200 C（无匹配链接） | 15–80 C（无匹配链接） |
| 大果冻 | 85.0×84.78×52.98 | 65–72 B（[gel_density](#gel_density)） | 0.25–0.85 C（无匹配链接） | 3–40 C（[gel_modulus](#gel_modulus)） | 1–8 C（无匹配链接） |
| 豆腐块 | 80.0×70.0×45.0 | 245–257 B（[tofu_density](#tofu_density)） | 0.3–0.85 C（无匹配链接） | 10–60 B（[tofu_modulus](#tofu_modulus)） | 0.5–8 C（[tofu_force](#tofu_force)） |
| 软解压球 | 70.0×70.0×70.0 | 20–35 B（[soft_ball](#soft_ball)） | 0.45–1.1 C（无匹配链接） | 15–120 C（无匹配链接） | 15–70 C（无匹配链接） |

## 证据与待核查问题

- 大多数摩擦只属于 C：没有对应 XHand 指腹的实测，排序清单只用于收集相对判断。[相对排序审阅单](dataset_48_parameter_ranking_review.md)。
- 水果、面包的相对硬度受到成熟度、接触面积及结构影响；材料 E、整物体在手指下的力—位移、损伤力是三个不同量。
- 纸、空心橡胶鸭、海绵和毛绒的结构不应只用均匀实体 E 判断；标出与手接触的面以及加载位置。PokeFlex 大海绵报告 1045 N/m，是整物体拟合刚度，不能直接当作杨氏模量。[来源](https://pokeflex-dataset.github.io/)
- 数值的可用性还依赖仿真中的刚体与 FEM 摩擦组合方式、单位、密度和接触力定义；此处未进行任何仿真标定。
- 对 v2 的遗漏、冲突和未决项的逐项记录见 [核对记录](dataset_48_parameter_audit_v3.md)。

## 样本与参考链接

- <a id="apple_silicone"></a> **apple_silicone**：苹果—硅胶垫最大静摩擦约 0.8 [来源](https://www.mdpi.com/2077-0472/12/11/1802)
- <a id="banana"></a> **banana**：多种食用香蕉样本带皮鲜果质量约 95–129 g，品种与状态不同 [来源](https://pmc.ncbi.nlm.nih.gov/articles/PMC4252470/)
- <a id="bottle"></a> **bottle**：150 ml HDPE 瓶 20 g、盖 3 g；不含洗护液 [来源](https://plasware.com/product/shampoo-bottle/112274191)
- <a id="bread_catalog"></a> **bread_catalog**：迷你小面包／凯撒面包 35 g、直径约 70–80 mm，部分需再烤 [来源](https://orizonwest.be/wp-content/uploads/2026/01/Diversifoods-Catalogus-BELUX-2025.03.pdf#page=62)
- <a id="bread_crumb"></a> **bread_crumb**：文献总结：50 mm 面包块压缩模量 8–18 kPa；与不同面包、面包皮及整只模型不能直接等同。 [来源](https://ifst.onlinelibrary.wiley.com/doi/10.1111/ijfs.13671)
- <a id="bread_modulus"></a> **bread_modulus**：50 mm 面包块平板压缩 E 8–18 kPa；与整面包仿真设定不同 [来源](https://academic.oup.com/view-large/484337088)
- <a id="bulb_mass"></a> **bulb_mass**：另一款 A60 LED 灯泡 40 g，材质与具体灯型待匹配 [来源](https://d.otto.de/files/ad271efb-4129-41fd-8b95-f362556146e8.pdf#page=3)
- <a id="bulb_size"></a> **bulb_size**：A60 灯泡直径 60 mm、高 110 mm [来源](https://www.assets.signify.com/is/content/Signify/Assets/philips-lighting/netherlands/20220102-led-lampen-en-buizen-led-ballonlampen.pdf#page=14)
- <a id="cake"></a> **cake**：单包装海绵蛋糕 50 g，形状与杯子蛋糕不完全相同 [来源](https://www.garden.com.hk/en/product/mainland/user/cake/sponge-cake/)
- <a id="cinnamon"></a> **cinnamon**：迷你肉桂卷 45 g 为冷冻生坯，烤后质量会变 [来源](https://www.kohberg.com/products-solutions/core-products/soft-dough/mini-cinnamon-roll/)
- <a id="cone_force"></a> **cone_force**：特定配方威化脆筒用 50 mm 圆柱压头、10 mm/min，压缩峰值 8.28–21.66 N；不一定是首次破裂力 [来源](https://www.sciencedirect.com/science/article/pii/S240584402300347X)
- <a id="container_case"></a> **container_case**：6 英寸 PP 盒每箱 171 个，整箱重 10.59 磅；平均每盒含箱均摊约 28.1 g，无法确知单盒净重及与模型的一致性。 [来源](https://www.innopak.com/wp-content/uploads/2020/09/Rigid_Microwavable_Carry_Out_Containers_4.1_IPSS.pdf)
- <a id="cup_spec"></a> **cup_spec**：单壁纸杯产品示例，质量与口径、高度相关 [来源](https://cupernican.com/paper-cups/8-oz-single-wall/)
- <a id="duck_spec"></a> **duck_spec**：PVC 玩具鸭 73×66×64 mm，35 g [来源](https://www.igopromo.ie/INTERSHOP/web/WFS/IGOPOST-IE-Site/en_IE/-/EUR/ViewProductPDF-Generate?ProductSKU=30083801#page=1)
- <a id="eggplant"></a> **eggplant**：特定茄子鲜果长度 160–220 mm、直径 85–110 mm [来源](https://bgbrisbane.com.au/wp-content/uploads/2016/12/Eggplant.pdf)
- <a id="foam_modulus"></a> **foam_modulus**：指定 PU 海绵样本压缩模量约 39 kPa [来源](https://www.mdpi.com/2079-4991/10/12/2365)
- <a id="food_modulus"></a> **food_modulus**：草莓、小番茄、青椒样本 E 29.55、410.3、166 kPa，每种一次 [来源](https://www.mdpi.com/2304-8158/12/22/4062)
- <a id="fruit_bg"></a> **fruit_bg**：FDA 水果单份量参考；部分是可食部分而非整果 [来源](https://www.fda.gov/food/food-labeling-nutrition/raw-fruits-poster-text-version-accessible-version)
- <a id="fruit_individual"></a> **fruit_individual**：同一研究 n=10：桃 136.57±8.40 g、苹果 160.70±14.34 g、猕猴桃 80.51±3.78 g、梨 173.30±12.22 g。尺寸及品种见原文；均值±标准差不是整体实物范围。 [来源](https://www.mdpi.com/2304-8158/14/14/2521)
- <a id="fruit_modulus"></a> **fruit_modulus**：猕猴桃、苹果、桃、梨整果平板表观模量 720、360、290、360 kPa；屈服／破裂另有表 [来源](https://pmc.ncbi.nlm.nih.gov/articles/PMC12294237/)
- <a id="gel_density"></a> **gel_density**：明胶水凝胶密度约 1009–1043 kg/m³，浓度相关，非所有食用果冻 [来源](https://static.cambridge.org/content/id/urn%3Acambridge.org%3Aid%3Aarticle%3AS0022112019006967/resource/name/S0022112019006967sup010.pdf)
- <a id="gel_modulus"></a> **gel_modulus**：2–8% 食品明胶凝胶数据集，配方、变形方式决定模量 [来源](https://pmc.ncbi.nlm.nih.gov/articles/PMC8479625/)
- <a id="glass_spec"></a> **glass_spec**：玻璃杯 60×103 mm，164 g [来源](https://www.okcandle.com/products/tempered-water-glass-glass-tumbler.html)
- <a id="glass_spec_2"></a> **glass_spec_2**：玻璃杯最大径 60.8 mm、高 100 mm，168±10 g [来源](https://bengalglass.com/tableware.php)
- <a id="goose_break"></a> **goose_break**：鹅蛋平板短轴破裂均值 74.169 N，长轴 105.319 N，接触条件非指腹 [来源](https://www.scielo.br/j/rbca/a/4JqwQZCVgppHgzCW3zK4tQr/?lang=en)
- <a id="goose_egg"></a> **goose_egg**：鹅蛋样本 126.15–215.35 g，均值 163.69 g [来源](https://pmc.ncbi.nlm.nih.gov/articles/PMC4788625/)
- <a id="goose_specific"></a> **goose_specific**：不同品种鹅蛋长 80.3–86.7 mm、宽 53.8–57 mm、质量 154.5–192.3 g（均值） [来源](https://agriculturejournals.cz/artkey/vet-202110-0004_estimation-of-the-external-quality-characteristics-of-goose-eggs-of-known-breadth-and-length.php)
- <a id="itf"></a> **itf**：常见 Type 1/2 网球质量 56.0–59.4 g、直径 65.4–68.6 mm [来源](https://m.itftennis.com/media/4421/2021-rules-of-tennis-english.pdf#page=22)
- <a id="kaiser"></a> **kaiser**：全烤迷你凯撒面包 35±3 g，直径 80±5 mm、高 35±5 mm [来源](https://shop.driesen.biz/image/pdf/nl/2103506.pdf)
- <a id="kiwi_size"></a> **kiwi_size**：490 个猕猴桃的质量均值 97.9 g、长度 65.9 mm。不是现有模型实测。 [来源](https://www.mdpi.com/1424-8220/16/7/1012)
- <a id="paper_deli"></a> **paper_deli**：DeliGrasp 空纸杯样本宽约 75 mm，质量 3.6 g；Fmin 是抓稳估算，不是损伤力。 [来源](https://deligrasp.github.io/assets/dg.pdf#page=3)
- <a id="peach_mass"></a> **peach_mass**：水蜜桃样本重力 1.20–2.27 N（约 122–231 g），三轴尺寸随样本变化；并非相同 62 mm 桃子的重量分布。 [来源](https://ijabe.org/index.php/ijabe/article/download/7901/pdf/30480#page=6)
- <a id="peach_silicone"></a> **peach_silicone**：桃—硅胶静摩擦约 1.044–1.328，两个载荷及速度 [来源](https://ijabe.org/index.php/ijabe/article/download/7901/pdf/30480#page=6)
- <a id="pencil_holder"></a> **pencil_holder**：塑料笔筒兼花盆样本 70×70×90 mm、40 g [来源](https://meekestrade.com/en/products/2022383-elami-bloempot-kunststof-blauw-9-cm)
- <a id="pet_spec"></a> **pet_spec**：500 ml PET 成品瓶 172×73 mm、22±1 g [来源](https://caledcontainers.com.au/wp-content/uploads/2025/11/PET500M2.pdf)
- <a id="plastic_cup"></a> **plastic_cup**：9 oz 塑料杯产品上口 90、底 53、高 77 mm，8.5 g [来源](https://variabox.com/wp-content/uploads/2024/04/variabox-catalogue-202404.pdf#page=11)
- <a id="plush"></a> **plush**：毛绒兔长 110、宽 90、高 150 mm，65 g [来源](https://www.uni-toys.de/en/floppy-eared-rabbit-beige-15-cm-height-plush-bunny-bh162a25-b)
- <a id="pot_spec"></a> **pot_spec**：塑料花盆样本 90×90×90 mm、43 g [来源](https://www.elho.com/en/products/jazz-round-mini/jazz-round-mini-9cm-living-black/)
- <a id="silicone_friction"></a> **silicone_friction**：硅橡胶—钢、纸板、木材等动摩擦数据，依赖接触压力及牌号 [来源](https://link.springer.com/content/pdf/10.1007/s11012-023-01719-5.pdf#page=8)
- <a id="silicone_glass"></a> **silicone_glass**：某硅胶指尖与玻璃瓶、塑料托盘静摩擦分别约 0.44、0.41 [来源](https://www.sciencedirect.com/science/article/abs/pii/S092188902500315X)
- <a id="soft_ball"></a> **soft_ball**：70 mm PU 泡沫解压球 25 g [来源](https://www.preseli.ie/datasheet.php?product_id=1441#page=1)
- <a id="softvt"></a> **softvt**：SoftVTBench 旧面包模型为仿真设定 [来源](https://softvtbench.github.io/)
- <a id="sponge_spec"></a> **sponge_spec**：厨房海绵产品 110×70×15 mm 18 g、96×57×15 mm 7 g，材质与层数不同 [来源](https://pub-mediabox-storage.rxweb-prd.com/exhibitor/document/exh-3fd23f8c-e36a-4294-afa6-1c3d905b6e1d/1d70d8c6-aed7-4233-970d-b745ce47d19b.pdf#page=6)
- <a id="strawberry"></a> **strawberry**：研究中草莓大小及质量随品种变化，引用范围 5.26–35 g [来源](https://www.mdpi.com/2311-7524/11/11/1281)
- <a id="strawberry_damage"></a> **strawberry_damage**：草莓 15 mm 探头、100 mm/min、7 N 压伤工况 [来源](https://www.jstage.jst.go.jp/article/ecb/60/2/60_137/_pdf)
- <a id="tea_spec"></a> **tea_spec**：陶瓷茶杯 75×75×60 mm，155 g [来源](https://pm.loveramics.com/pp/pro-tea_en_pp_landscape.pdf#page=13)
- <a id="tofu_density"></a> **tofu_density**：受试豆腐密度 1.02–1.07 g/cm³；配方不同 [来源](https://ir.canterbury.ac.nz/server/api/core/bitstreams/bd7c148a-834b-4cbe-a412-deb87737bf16/content#page=171)
- <a id="tofu_force"></a> **tofu_force**：豆腐条剪切实验平均峰值约 886–1337 gf，不是指尖压碎阈值 [来源](https://www.stablemicrosystems.com/blog/2021/tofu-texture/)
- <a id="tofu_modulus"></a> **tofu_modulus**：两种豆腐样本由剪切模量换算 E 约 26.53、27.08 kPa [来源](https://www.nature.com/articles/s41538-024-00330-6)
- <a id="tomato_silicone"></a> **tomato_silicone**：番茄—Dragon Skin 30 静摩擦 1.41；研究还报告特定设计的非破坏夹持力 11.13 N，不等于 XHand 单指阈值 [来源](https://ijabe.org/index.php/ijabe/article/download/6672/pdf/24399#page=11)
- <a id="veg_bg"></a> **veg_bg**：FDA 蔬菜单份量参考；需确认整果或可食部分 [来源](https://www.fda.gov/food/food-labeling-nutrition/nutrition-information-raw-vegetables)
- <a id="wafer_spec"></a> **wafer_spec**：空威化卷样本直径 26 mm、2.6 g；另有脆筒质量样本 [来源](https://lekorna.com/en/products/b2b)
- <a id="wood_density"></a> **wood_density**：USDA 木材密度参考，木材材种、含水率与结构需匹配 [来源](https://research.fs.usda.gov/download/treesearch/5914.pdf)
- <a id="ycb"></a> **ycb**：YCB 标称实物物品表；外形、内容物和缩放需匹配 [来源](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/Archive/EECS-2016-142.pdf#page=82)
