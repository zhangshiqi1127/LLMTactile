# 48 个物体：独立参数候选 v2（待审阅）

本表为独立草案，不接入旧 16、模型、仿真、训练或测试。每行端点是研究用初步假设，不是实物范围、测量置信区间或已验证分布。尺寸为当前资产包围盒，暂固定 1.0 倍；质量范围用于备选实物，**不能未经一致性检查对同一几何独立随机采样**。各参数的资料标签只代表相关样本或背景，不证明区间端点。

本轮变化：桃 80–230 g；鹅蛋 120–220 g；空卷 2.5–12 g；笔筒 35–180 g；厨房海绵 4–20 g；明胶果冻 65–72 g；豆腐 245–257 g；假设 PU 泡沫解压球 20–35 g。桃、番茄的摩擦上限放宽；猕猴桃整果表观 E 上限扩至 800 kPa。其余数值沿用 v1 草案，**沿用不意味着已经验证**。

新候选的果冻与豆腐质量按当前 FEM 体积和类似样品密度计算；范围随材质不同变化。软解压球明确按 PU 泡沫球假设；改成凝胶填充需重新定质量、弹性和表面摩擦。用户讨论选择对象时可据此比较，不代表现在已经选定真实型号。

摩擦是唯一的指腹—物体有效接触对候选。苹果／桃／番茄有硅胶近似接触实验；钢、纸板、木等有硅橡胶对接面实验；玻璃和塑料有硅胶指尖试验。其他大多为弱类比或经验假设。动／静摩擦和不同硅胶牌号不可当成 XHand 的实测值；某些 μ 可以大于 1。旧轨迹只作仿真可行量级基线，不反推出真实参数。

E 对刚体物体只描述软硬，不在当前刚体求解中产生变形；纸、空壳、毛绒、橡胶鸭不能仅凭均匀实体 E 模拟其结构。E=— 表示尚未设可用模量。损伤 F 仍为 v1 的未标定合成情景，按单接触区域慢速法向力定义，与旧面包按拇指力的实现不完全相同；对坚固物体不应为了生成损坏而将这些值视为真实阈值，后续也可以选不判损坏。参考实验可能为压伤、切割或整果屈服，不等同阈值。

质量和尺寸的新增核对：玻璃杯示例约 60×103 mm、164 g；陶瓷茶杯 75×75×60 mm、155 g；灯泡示例约 60×110 mm，另一 A60 样品 40 g；鹅蛋研究样本 126–215 g；迷你凯撒面包示例 35±3 g、直径 80±5 mm；15 cm 毛绒兔示例 65 g。具体型号和当前模型仍有差异。已有 YCB、网球、纸杯、塑料瓶等来源详见 [证据补查 v2](dataset_48_parameter_evidence_v2.md)。

**证据等级**：每格资料有链接的是对应属性的相似样本或设定，并非当前物体实测；“未有匹配值”不等于真实数值为零。以前 v1 将许多背景来源同时挂到摩擦／损伤的做法不足，v2 新增按字段记录的来源。

| 物体 | 模型尺寸 mm | 质量 g / 样品证据 | 指腹接触对 μ / 样品证据 | E kPa / 样品证据 | 损伤 F N / 相关实验 |
|---|---|---|---|---|---|
| 草莓 | 45.22×45.29×45.68 | 12–35 / [strawberry](#strawberry) | 0.45–1.0 / 未有匹配值 | 15–80 / [food_modulus](#food_modulus) | 3–12 / [strawberry_damage](#strawberry_damage) |
| 桃子 | 62.12×62.63×58.64 | 80–230 / 未有匹配值 | 0.4–1.4 / [peach_silicone](#peach_silicone) | 40–300 / [fruit_modulus](#fruit_modulus) | 4–20 / [fruit_modulus](#fruit_modulus) |
| 柠檬 | 60.59×59.3×53.02 | 60–130 / [fruit_bg](#fruit_bg) | 0.4–0.9 / 未有匹配值 | 150–1200 / 未有匹配值 | 10–40 / 未有匹配值 |
| 李子 | 57.19×54.94×53.04 | 40–85 / [fruit_bg](#fruit_bg) | 0.3–0.8 / 未有匹配值 | 40–300 / 未有匹配值 | 4–20 / 未有匹配值 |
| 纸杯 | 68.5×68.5×82.0 | 5–15 / [cup_spec](#cup_spec) | 0.4–0.9 / [silicone_friction](#silicone_friction) | — / 未有匹配值 | 1–8 / 未有匹配值 |
| 玻璃杯 | 56.05×56.05×100.0 | 90–220 / [glass_spec](#glass_spec)、[glass_spec_2](#glass_spec_2) | 0.25–0.75 / [silicone_glass](#silicone_glass) | — / 未有匹配值 | 8–40 / 未有匹配值 |
| 陶瓷茶杯 | 95.13×77.98×65.0 | 100–220 / [tea_spec](#tea_spec) | 0.25–0.75 / 未有匹配值 | — / 未有匹配值 | 10–60 / 未有匹配值 |
| 灯泡 | 65.91×65.91×110.0 | 20–50 / [bulb_size](#bulb_size)、[bulb_mass](#bulb_mass) | 0.25–0.75 / 未有匹配值 | — / 未有匹配值 | 3–20 / 未有匹配值 |
| 网球 | 66.98×67.03×66.46 | 55–60 / [itf](#itf)、[ycb](#ycb) | 0.55–1.1 / 未有匹配值 | — / 未有匹配值 | 30–100 / 未有匹配值 |
| 泡沫块 | 52.56×77.87×51.19 | 20–50 / [ycb](#ycb) | 0.5–1.1 / 未有匹配值 | 20–100 / 未有匹配值 | 20–80 / 未有匹配值 |
| 番茄汤罐头 | 67.91×67.74×101.86 | 320–380 / [ycb](#ycb) | 0.25–0.75 / [silicone_friction](#silicone_friction) | — / 未有匹配值 | 30–120 / 未有匹配值 |
| 鹅蛋（横放） | 55.53×76.95×55.66 | 120–220 / [goose_egg](#goose_egg)、[goose_specific](#goose_specific) | 0.3–0.8 / 未有匹配值 | — / 未有匹配值 | 20–100 / [goose_break](#goose_break) |
| 肉桂卷 | 70.0×69.69×46.21 | 20–35 / [cinnamon](#cinnamon) | 0.5–1.0 / 未有匹配值 | 40–100 / [softvt](#softvt)、[bread_modulus](#bread_modulus) | 3–12 / 未有匹配值 |
| 编织面包 | 90.0×53.43×31.82 | 18–35 / 未有匹配值 | 0.5–1.0 / 未有匹配值 | 50–120 / [softvt](#softvt)、[bread_modulus](#bread_modulus) | 3–14 / 未有匹配值 |
| 凯撒面包 | 70.0×68.08×33.99 | 25–45 / [kaiser](#kaiser)、[bread_catalog](#bread_catalog) | 0.5–1.0 / 未有匹配值 | 100–250 / [softvt](#softvt)、[bread_modulus](#bread_modulus) | 4–20 / 未有匹配值 |
| 芝麻面包圈 | 66.72×75.0×21.34 | 15–30 / 未有匹配值 | 0.5–1.0 / 未有匹配值 | 70–170 / [softvt](#softvt)、[bread_modulus](#bread_modulus) | 3–16 / 未有匹配值 |
| 香蕉 | 108.94×178.45×36.74 | 100–180 / [banana](#banana) | 0.35–0.85 / 未有匹配值 | 50–350 / 未有匹配值 | 5–25 / 未有匹配值 |
| 苹果 | 75.45×74.87×71.89 | 130–240 / [fruit_bg](#fruit_bg) | 0.35–1.0 / [apple_silicone](#apple_silicone) | 150–1500 / [fruit_modulus](#fruit_modulus) | 12–55 / [fruit_modulus](#fruit_modulus) |
| 橙子 | 72.16×73.99×71.35 | 100–210 / [fruit_bg](#fruit_bg) | 0.4–1.0 / 未有匹配值 | 120–1000 / 未有匹配值 | 12–50 / 未有匹配值 |
| 猕猴桃 | 75.0×59.28×52.9 | 70–115 / [fruit_bg](#fruit_bg) | 0.35–0.95 / 未有匹配值 | 40–800 / [fruit_modulus](#fruit_modulus) | 5–25 / [fruit_modulus](#fruit_modulus) |
| 梨 | 66.55×100.46×65.66 | 100–210 / [fruit_bg](#fruit_bg) | 0.35–0.95 / 未有匹配值 | 80–700 / [fruit_modulus](#fruit_modulus) | 8–40 / [fruit_modulus](#fruit_modulus) |
| 番茄 | 80.0×76.44×69.88 | 100–210 / [veg_bg](#veg_bg) | 0.3–1.5 / [tomato_silicone](#tomato_silicone) | 80–600 / [food_modulus](#food_modulus) | 5–25 / [tomato_silicone](#tomato_silicone) |
| 茄子 | 213.4×77.01×76.33 | 150–380 / [eggplant](#eggplant) | 0.3–0.8 / 未有匹配值 | 80–600 / 未有匹配值 | 8–40 / 未有匹配值 |
| 彩椒 | 85.62×90.0×66.35 | 90–190 / [veg_bg](#veg_bg) | 0.3–0.85 / 未有匹配值 | 80–400 / [food_modulus](#food_modulus) | 7–35 / 未有匹配值 |
| 薄纸盒 | 74.02×29.61×116.6 | 8–35 / 未有匹配值 | 0.4–0.9 / [silicone_friction](#silicone_friction) | — / 未有匹配值 | 2–15 / 未有匹配值 |
| 纸筒 | 50.0×50.0×100.0 | 8–30 / 未有匹配值 | 0.4–0.95 / [silicone_friction](#silicone_friction) | — / 未有匹配值 | 3–20 / 未有匹配值 |
| 空薄塑料瓶 | 51.28×51.28×200.0 | 10–35 / [pet_spec](#pet_spec) | 0.3–0.8 / 未有匹配值 | — / 未有匹配值 | 2–12 / 未有匹配值 |
| 薄塑料餐盒 | 148.05×152.4×51.01 | 15–45 / 未有匹配值 | 0.3–0.8 / [silicone_glass](#silicone_glass) | — / 未有匹配值 | 3–18 / 未有匹配值 |
| 薄塑料杯 | 90.18×90.18×100.0 | 5–18 / [plastic_cup](#plastic_cup) | 0.3–0.8 / 未有匹配值 | — / 未有匹配值 | 1–8 / 未有匹配值 |
| 粗蛋卷 | 38.15×36.24×93.49 | 2.5–12 / [wafer_spec](#wafer_spec) | 0.4–0.9 / 未有匹配值 | — / 未有匹配值 | 0.5–5 / 未有匹配值 |
| 空冰淇淋脆筒 | 62.97×62.97×100.0 | 4–18 / [wafer_spec](#wafer_spec) | 0.4–0.95 / 未有匹配值 | — / 未有匹配值 | 0.5–6 / [cone_force](#cone_force) |
| 薄壁花盆 | 94.11×94.21×86.44 | 20–80 / [pot_spec](#pot_spec) | 0.35–0.85 / 未有匹配值 | — / 未有匹配值 | 4–25 / 未有匹配值 |
| 金枪鱼罐头 | 85.56×85.54×33.54 | 140–210 / [ycb](#ycb) | 0.25–0.75 / [silicone_friction](#silicone_friction) | — / 未有匹配值 | 30–120 / 未有匹配值 |
| 小食品盒 | 89.4×101.11×30.07 | 60–130 / [ycb](#ycb) | 0.4–0.9 / 未有匹配值 | — / 未有匹配值 | 10–45 / 未有匹配值 |
| 木块 | 73.14×72.83×145.0 | 250–650 / [wood_density](#wood_density) | 0.4–1.0 / [silicone_friction](#silicone_friction) | — / 未有匹配值 | 30–120 / 未有匹配值 |
| 塑料机器人玩具 | 69.47×45.81×79.18 | 30–120 / 未有匹配值 | 0.3–0.9 / 未有匹配值 | — / 未有匹配值 | 20–80 / 未有匹配值 |
| 洗护瓶 | 51.07×32.4×160.0 | 100–250 / [bottle](#bottle) | 0.3–0.85 / 未有匹配值 | — / 未有匹配值 | 15–70 / 未有匹配值 |
| 金属文具盒 | 231.3×99.3×34.0 | 80–250 / 未有匹配值 | 0.25–0.8 / [silicone_friction](#silicone_friction) | — / 未有匹配值 | 25–100 / 未有匹配值 |
| 马克杯 | 116.98×93.13×81.3 | 100–200 / [ycb](#ycb) | 0.25–0.8 / [silicone_friction](#silicone_friction) | — / 未有匹配值 | 20–100 / 未有匹配值 |
| 笔筒 | 100.0×100.0×100.0 | 35–180 / [pencil_holder](#pencil_holder) | 0.3–0.85 / 未有匹配值 | — / 未有匹配值 | 15–70 / 未有匹配值 |
| 厨房海绵 | 110.0×73.53×27.5 | 4–20 / [sponge_spec](#sponge_spec) | 0.5–1.2 / 未有匹配值 | 15–80 / [foam_modulus](#foam_modulus) | 10–45 / 未有匹配值 |
| 天然沐浴海绵 | 120.0×79.21×77.22 | 8–35 / 未有匹配值 | 0.55–1.2 / 未有匹配值 | 10–80 / [foam_modulus](#foam_modulus) | 8–40 / 未有匹配值 |
| 杯子蛋糕 | 86.33×87.16×90.0 | 45–100 / [cake](#cake) | 0.5–1.0 / 未有匹配值 | 15–70 / 未有匹配值 | 2–12 / 未有匹配值 |
| 小毛绒兔 | 80.43×90.25×130.0 | 20–70 / [plush](#plush) | 0.5–1.1 / 未有匹配值 | 10–100 / 未有匹配值 | 15–60 / 未有匹配值 |
| 橡胶鸭 | 69.19×90.0×75.52 | 25–65 / [duck_spec](#duck_spec) | 0.45–1.1 / 未有匹配值 | 30–200 / 未有匹配值 | 15–80 / 未有匹配值 |
| 大果冻 | 85.0×84.78×52.98 | 65–72 / [gel_density](#gel_density) | 0.25–0.85 / 未有匹配值 | 3–40 / [gel_modulus](#gel_modulus) | 1–8 / 未有匹配值 |
| 豆腐块 | 80.0×70.0×45.0 | 245–257 / [tofu_density](#tofu_density) | 0.3–0.85 / 未有匹配值 | 10–60 / [tofu_modulus](#tofu_modulus) | 0.5–8 / [tofu_force](#tofu_force) |
| 软解压球 | 70.0×70.0×70.0 | 20–35 / [soft_ball](#soft_ball) | 0.45–1.1 / 未有匹配值 | 15–120 / 未有匹配值 | 15–70 / 未有匹配值 |

## 来源与条件

下列新资料的样本、条件与关联对象如上；原有资料见 [v1](dataset_48_parameter_candidates_v1.md) 与 [证据补查 v2](dataset_48_parameter_evidence_v2.md)。

- <a id="glass_spec"></a> **glass_spec**：玻璃杯 60×103 mm，164 g。[来源](https://www.okcandle.com/products/tempered-water-glass-glass-tumbler.html)
- <a id="glass_spec_2"></a> **glass_spec_2**：玻璃杯最大径 60.8 mm、高 100 mm，168±10 g。[来源](https://bengalglass.com/tableware.php)
- <a id="tea_spec"></a> **tea_spec**：陶瓷茶杯 75×75×60 mm，155 g。[来源](https://pm.loveramics.com/pp/pro-tea_en_pp_landscape.pdf#page=13)
- <a id="bulb_size"></a> **bulb_size**：A60 灯泡直径 60 mm、高 110 mm。[来源](https://www.assets.signify.com/is/content/Signify/Assets/philips-lighting/netherlands/20220102-led-lampen-en-buizen-led-ballonlampen.pdf#page=14)
- <a id="bulb_mass"></a> **bulb_mass**：另一款 A60 LED 灯泡 40 g，材质与具体灯型待匹配。[来源](https://d.otto.de/files/ad271efb-4129-41fd-8b95-f362556146e8.pdf#page=3)
- <a id="goose_egg"></a> **goose_egg**：鹅蛋样本 126.15–215.35 g，均值 163.69 g。[来源](https://pmc.ncbi.nlm.nih.gov/articles/PMC4788625/)
- <a id="goose_specific"></a> **goose_specific**：不同品种鹅蛋长 80.3–86.7 mm、宽 53.8–57 mm、质量 154.5–192.3 g（均值）。[来源](https://agriculturejournals.cz/artkey/vet-202110-0004_estimation-of-the-external-quality-characteristics-of-goose-eggs-of-known-breadth-and-length.php)
- <a id="kaiser"></a> **kaiser**：全烤迷你凯撒面包 35±3 g，直径 80±5 mm、高 35±5 mm。[来源](https://shop.driesen.biz/image/pdf/nl/2103506.pdf)
- <a id="cinnamon"></a> **cinnamon**：迷你肉桂卷 45 g 为冷冻生坯，烤后质量会变。[来源](https://www.kohberg.com/products-solutions/core-products/soft-dough/mini-cinnamon-roll/)
- <a id="bread_catalog"></a> **bread_catalog**：迷你小面包／凯撒面包 35 g、直径约 70–80 mm，部分需再烤。[来源](https://orizonwest.be/wp-content/uploads/2026/01/Diversifoods-Catalogus-BELUX-2025.03.pdf#page=62)
- <a id="plush"></a> **plush**：毛绒兔长 110、宽 90、高 150 mm，65 g。[来源](https://www.uni-toys.de/en/floppy-eared-rabbit-beige-15-cm-height-plush-bunny-bh162a25-b)
- <a id="cake"></a> **cake**：单包装海绵蛋糕 50 g，形状与杯子蛋糕不完全相同。[来源](https://www.garden.com.hk/en/product/mainland/user/cake/sponge-cake/)
- <a id="bottle"></a> **bottle**：150 ml HDPE 瓶 20 g、盖 3 g；不含洗护液。[来源](https://plasware.com/product/shampoo-bottle/112274191)
- <a id="eggplant"></a> **eggplant**：特定茄子鲜果长度 160–220 mm、直径 85–110 mm。[来源](https://bgbrisbane.com.au/wp-content/uploads/2016/12/Eggplant.pdf)
- <a id="strawberry"></a> **strawberry**：研究中草莓大小及质量随品种变化，引用范围 5.26–35 g。[来源](https://www.mdpi.com/2311-7524/11/11/1281)
- <a id="banana"></a> **banana**：多种食用香蕉样本带皮鲜果质量约 95–129 g，品种与状态不同。[来源](https://pmc.ncbi.nlm.nih.gov/articles/PMC4252470/)
- <a id="tofu_density"></a> **tofu_density**：受试豆腐密度 1.02–1.07 g/cm³；配方不同。[来源](https://ir.canterbury.ac.nz/server/api/core/bitstreams/bd7c148a-834b-4cbe-a412-deb87737bf16/content#page=171)
- <a id="gel_density"></a> **gel_density**：明胶水凝胶密度约 1009–1043 kg/m³，浓度相关，非所有食用果冻。[来源](https://static.cambridge.org/content/id/urn%3Acambridge.org%3Aid%3Aarticle%3AS0022112019006967/resource/name/S0022112019006967sup010.pdf)
- <a id="soft_ball"></a> **soft_ball**：70 mm PU 泡沫解压球 25 g。[来源](https://www.preseli.ie/datasheet.php?product_id=1441#page=1)
- <a id="silicone_glass"></a> **silicone_glass**：某硅胶指尖与玻璃瓶、塑料托盘静摩擦分别约 0.44、0.41。[来源](https://www.sciencedirect.com/science/article/abs/pii/S092188902500315X)
- <a id="silicone_friction"></a> **silicone_friction**：硅橡胶—钢、纸板、木材等动摩擦数据，依赖接触压力及牌号。[来源](https://link.springer.com/content/pdf/10.1007/s11012-023-01719-5.pdf#page=8)
- <a id="apple_silicone"></a> **apple_silicone**：苹果—硅胶垫最大静摩擦约 0.8。[来源](https://www.mdpi.com/2077-0472/12/11/1802)
- <a id="peach_silicone"></a> **peach_silicone**：桃—硅胶静摩擦约 1.044–1.328，两个载荷及速度。[来源](https://ijabe.org/index.php/ijabe/article/download/7901/pdf/30480#page=6)
- <a id="tomato_silicone"></a> **tomato_silicone**：番茄—Dragon Skin 30 静摩擦 1.41；研究还报告特定设计的非破坏夹持力 11.13 N，不等于 XHand 单指阈值。[来源](https://ijabe.org/index.php/ijabe/article/download/6672/pdf/24399#page=11)
- <a id="fruit_modulus"></a> **fruit_modulus**：猕猴桃、苹果、桃、梨整果平板表观模量 720、360、290、360 kPa；屈服／破裂另有表。[来源](https://pmc.ncbi.nlm.nih.gov/articles/PMC12294237/)
- <a id="food_modulus"></a> **food_modulus**：草莓、小番茄、青椒样本 E 29.55、410.3、166 kPa，每种一次。[来源](https://www.mdpi.com/2304-8158/12/22/4062)
- <a id="bread_modulus"></a> **bread_modulus**：50 mm 面包块平板压缩 E 8–18 kPa；与整面包仿真设定不同。[来源](https://academic.oup.com/view-large/484337088)
- <a id="softvt"></a> **softvt**：SoftVTBench 旧面包模型为仿真设定。[来源](https://softvtbench.github.io/)
- <a id="tofu_modulus"></a> **tofu_modulus**：两种豆腐样本由剪切模量换算 E 约 26.53、27.08 kPa。[来源](https://www.nature.com/articles/s41538-024-00330-6)
- <a id="foam_modulus"></a> **foam_modulus**：指定 PU 海绵样本压缩模量约 39 kPa。[来源](https://www.mdpi.com/2079-4991/10/12/2365)
- <a id="gel_modulus"></a> **gel_modulus**：2–8% 食品明胶凝胶数据集，配方、变形方式决定模量。[来源](https://pmc.ncbi.nlm.nih.gov/articles/PMC8479625/)
- <a id="strawberry_damage"></a> **strawberry_damage**：草莓 15 mm 探头、100 mm/min、7 N 压伤工况。[来源](https://www.jstage.jst.go.jp/article/ecb/60/2/60_137/_pdf)
- <a id="tofu_force"></a> **tofu_force**：豆腐条剪切实验平均峰值约 886–1337 gf，不是指尖压碎阈值。[来源](https://www.stablemicrosystems.com/blog/2021/tofu-texture/)
- <a id="goose_break"></a> **goose_break**：鹅蛋平板短轴破裂均值 74.169 N，长轴 105.319 N，接触条件非指腹。[来源](https://www.scielo.br/j/rbca/a/4JqwQZCVgppHgzCW3zK4tQr/?lang=en)
- <a id="cone_force"></a> **cone_force**：特定配方威化脆筒用 50 mm 圆柱压头、10 mm/min，压缩峰值 8.28–21.66 N；不一定是首次破裂力。[来源](https://www.sciencedirect.com/science/article/pii/S240584402300347X)
- <a id="ycb"></a> **ycb**：YCB 标称实物物品表；外形、内容物和缩放需匹配。[来源](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/Archive/EECS-2016-142.pdf#page=82)
- <a id="itf"></a> **itf**：常见 Type 1/2 网球质量 56.0–59.4 g、直径 65.4–68.6 mm。[来源](https://m.itftennis.com/media/4421/2021-rules-of-tennis-english.pdf#page=22)
- <a id="cup_spec"></a> **cup_spec**：单壁纸杯产品示例，质量与口径、高度相关。[来源](https://cupernican.com/paper-cups/8-oz-single-wall/)
- <a id="pet_spec"></a> **pet_spec**：500 ml PET 成品瓶 172×73 mm、22±1 g。[来源](https://caledcontainers.com.au/wp-content/uploads/2025/11/PET500M2.pdf)
- <a id="plastic_cup"></a> **plastic_cup**：9 oz 塑料杯产品上口 90、底 53、高 77 mm，8.5 g。[来源](https://variabox.com/wp-content/uploads/2024/04/variabox-catalogue-202404.pdf#page=11)
- <a id="pot_spec"></a> **pot_spec**：塑料花盆样本 90×90×90 mm、43 g。[来源](https://www.elho.com/en/products/jazz-round-mini/jazz-round-mini-9cm-living-black/)
- <a id="pencil_holder"></a> **pencil_holder**：塑料笔筒兼花盆样本 70×70×90 mm、40 g。[来源](https://meekestrade.com/en/products/2022383-elami-bloempot-kunststof-blauw-9-cm)
- <a id="wafer_spec"></a> **wafer_spec**：空威化卷样本直径 26 mm、2.6 g；另有脆筒质量样本。[来源](https://lekorna.com/en/products/b2b)
- <a id="sponge_spec"></a> **sponge_spec**：厨房海绵产品 110×70×15 mm 18 g、96×57×15 mm 7 g，材质与层数不同。[来源](https://pub-mediabox-storage.rxweb-prd.com/exhibitor/document/exh-3fd23f8c-e36a-4294-afa6-1c3d905b6e1d/1d70d8c6-aed7-4233-970d-b745ce47d19b.pdf#page=6)
- <a id="duck_spec"></a> **duck_spec**：PVC 玩具鸭 73×66×64 mm，35 g。[来源](https://www.igopromo.ie/INTERSHOP/web/WFS/IGOPOST-IE-Site/en_IE/-/EUR/ViewProductPDF-Generate?ProductSKU=30083801#page=1)
- <a id="fruit_bg"></a> **fruit_bg**：FDA 水果单份量参考；部分是可食部分而非整果。[来源](https://www.fda.gov/food/food-labeling-nutrition/raw-fruits-poster-text-version-accessible-version)
- <a id="veg_bg"></a> **veg_bg**：FDA 蔬菜单份量参考；需确认整果或可食部分。[来源](https://www.fda.gov/food/food-labeling-nutrition/nutrition-information-raw-vegetables)
- <a id="wood_density"></a> **wood_density**：USDA 木材密度参考，木材材种、含水率与结构需匹配。[来源](https://research.fs.usda.gov/download/treesearch/5914.pdf)

## 尚未解决与后续核对

- 大部分物体没有 XHand 接触摩擦实测；没有关联链接的对象，当前摩擦仅保留 v1 经验范围。要先确认指腹接触层牌号和干湿表面，再讨论实物排序。
- 鹅蛋平板压缩破裂均值按短／长轴分别约 74／105 N；脆筒在 50 mm 压头下的压缩峰值 8.28–21.66 N，超出 v1 的 0.5–6 N。工况和首次破裂判据均不同，不能直接覆盖 v1，但须优先复核。玻璃、瓷器、纸筒、脆卷、薄盒及弹性薄壳的破坏力缺少匹配指尖条件；对应 F 均为未验证合成假设。坚固物体是否判损坏须按任务和手的实际能力决定。
- 原有 v1 的参考来源在质量一栏可能是通用背景；字段链接为空时不要误解为没有任何参考，应结合证据补查 v2 查看。体网格体积与视觉外形不完全一致的对象需要再核对。
- 真正接入前必须单独验证刚体接触与 FEM 接触的系数映射、实际滑落及接触力定义；不改变旧配置、不提前运行抓取实验。
