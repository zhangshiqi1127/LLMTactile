# 48 个物体参数来源审计 v1

审计日期：2026-12-15。范围为独立工作区的 v9 候选表，对照主工作区 v3 证据记录、原 16 个物体采集代码及项目现有资产记录。这里只核查记录和代码，没有逐篇重新验证资料，也没有实测。v9 并未整体接入旧模型或训练；AG 的 12 软体路径在独立工作区已有初检，实际只做过豆腐一组动态冒烟，不能称作 48 项全部通过。

数据：[v9 JSON](/home/sai/Documents/ChatGPT/Shiqi/tactile-genesis-ag/docs/dataset_48_nominal_parameter_review_v9.json) · [v9 说明](/home/sai/Documents/ChatGPT/Shiqi/tactile-genesis-ag/docs/dataset_48_nominal_parameter_review_v9.md) · [v3 逐项证据](dataset_48_parameter_candidates_v3.md) · [AG 初检](../outputs/risk_mvp/ag_soft_build_check_20261215/README.md)。

## 如何读表

- 质量 A/B/C 是已有记录对资料匹配程度的粗分，不是测量准确率。A 为同款或标准参照、B 为同类/密度参照、C 为较弱参照或经验；具体候选多数仍由范围中点或用户判断选择，不是将数据库质量原值直接拷贝。未列出外部来源不代表世界上不存在资料。
- 摩擦的 3 个锚点仅与相近实验接近，均非 XHand 接触实测；其余是人定排序或估计，括号中的文献是背景，不证明当前点值。
- E 单位 kPa；τ 是整体 RMS 位移占包围盒对角线的百分数，不等于永久损坏的实测阈值。36 个刚体中如有背景 E，仅供描述，不驱动变形。
- **48 项损伤力区间均为人为确定的情景候选**，单位 N，指单个局部接触区域；有些对象有不同工况的实验背景，但区间端点没有被验证。它与软体 τ 是两种不同判据。
- 当前尺寸是网格处理后的包围盒；密度按候选质量除网格体积计算。二者不是直接测得的相同物体物性。

## 48 项逐物体清单

### 局部易损

| 物体 | 质量 g / 资料 | 摩擦 μ / 资料 | 材料和形变容许值 | 人定损伤区间 N |
|---|---|---|---|---|
| 草莓 | 43；同类或密度参照：[strawberry](dataset_48_parameter_candidates_v3.md#strawberry) | 0.82；经验排序 | 刚体；E=29.55 仅背景（[food_modulus](dataset_48_parameter_candidates_v3.md#food_modulus)） | 3–12 |
| 桃子 | 117；同类或密度参照：[fruit_individual](dataset_48_parameter_candidates_v3.md#fruit_individual)、[peach_mass](dataset_48_parameter_candidates_v3.md#peach_mass) | 0.82；经验排序（背景：[peach_silicone](dataset_48_parameter_candidates_v3.md#peach_silicone)） | 刚体；E=290 仅背景（[fruit_modulus](dataset_48_parameter_candidates_v3.md#fruit_modulus)） | 4–20 |
| 柠檬 | 95；弱参照/经验：[fruit_bg](dataset_48_parameter_candidates_v3.md#fruit_bg) | 0.82；经验排序 | 刚体；E=675 仅背景（经验） | 10–35 |
| 李子 | 62.5；弱参照/经验：[fruit_bg](dataset_48_parameter_candidates_v3.md#fruit_bg) | 0.76；经验排序 | 刚体；E=170 仅背景（经验） | 4–16 |
| 香蕉 | 140；同类或密度参照：[banana](dataset_48_parameter_candidates_v3.md#banana) | 0.85；经验排序 | 刚体；E=200 仅背景（经验） | 5–20 |
| 苹果 | 185；同类或密度参照：[fruit_bg](dataset_48_parameter_candidates_v3.md#fruit_bg)、[fruit_individual](dataset_48_parameter_candidates_v3.md#fruit_individual) | 0.8；[相近实验锚点](https://www.mdpi.com/2077-0472/12/11/1802) | 刚体；E=360 仅背景（[fruit_modulus](dataset_48_parameter_candidates_v3.md#fruit_modulus)） | 12–50 |
| 橙子 | 155；弱参照/经验：[fruit_bg](dataset_48_parameter_candidates_v3.md#fruit_bg) | 0.82；经验排序 | 刚体；E=560 仅背景（经验） | 10–40 |
| 猕猴桃 | 92.5；同类或密度参照：[fruit_bg](dataset_48_parameter_candidates_v3.md#fruit_bg)、[fruit_individual](dataset_48_parameter_candidates_v3.md#fruit_individual)、[kiwi_size](dataset_48_parameter_candidates_v3.md#kiwi_size) | 0.82；经验排序 | 刚体；E=720 仅背景（[fruit_modulus](dataset_48_parameter_candidates_v3.md#fruit_modulus)） | 5–20 |
| 梨 | 155；同类或密度参照：[fruit_bg](dataset_48_parameter_candidates_v3.md#fruit_bg)、[fruit_individual](dataset_48_parameter_candidates_v3.md#fruit_individual) | 0.8；经验排序 | 刚体；E=360 仅背景（[fruit_modulus](dataset_48_parameter_candidates_v3.md#fruit_modulus)） | 8–35 |
| 番茄 | 155；弱参照/经验：[veg_bg](dataset_48_parameter_candidates_v3.md#veg_bg) | 0.76；经验排序（背景：[tomato_silicone](dataset_48_parameter_candidates_v3.md#tomato_silicone)） | 刚体；E=410.3 仅背景（[food_modulus](dataset_48_parameter_candidates_v3.md#food_modulus)） | 5–20 |
| 茄子 | 265；弱参照/经验：[eggplant](dataset_48_parameter_candidates_v3.md#eggplant) | 0.76；经验排序 | 刚体；E=340 仅背景（经验） | 8–35 |
| 彩椒 | 140；弱参照/经验：[veg_bg](dataset_48_parameter_candidates_v3.md#veg_bg) | 0.72；经验排序 | 刚体；E=166 仅背景（[food_modulus](dataset_48_parameter_candidates_v3.md#food_modulus)） | 6–25 |

### 薄壁与脆弱结构

| 物体 | 质量 g / 资料 | 摩擦 μ / 资料 | 材料和形变容许值 | 人定损伤区间 N |
|---|---|---|---|---|
| 纸杯 | 9；同类或密度参照：[cup_spec](dataset_48_parameter_candidates_v3.md#cup_spec)、[paper_deli](dataset_48_parameter_candidates_v3.md#paper_deli) | 0.86；经验排序（背景：[silicone_friction](dataset_48_parameter_candidates_v3.md#silicone_friction)） | 刚体；无 E | 1–6 |
| 玻璃杯 | 155；同类或密度参照：[glass_spec](dataset_48_parameter_candidates_v3.md#glass_spec)、[glass_spec_2](dataset_48_parameter_candidates_v3.md#glass_spec_2) | 0.44；[相近实验锚点](https://www.sciencedirect.com/science/article/abs/pii/S092188902500315X) | 刚体；无 E | 15–60 |
| 陶瓷茶杯 | 160；同类或密度参照：[tea_spec](dataset_48_parameter_candidates_v3.md#tea_spec) | 0.49；经验排序 | 刚体；无 E | 40–120 |
| 灯泡 | 35；同类或密度参照：[bulb_size](dataset_48_parameter_candidates_v3.md#bulb_size)、[bulb_mass](dataset_48_parameter_candidates_v3.md#bulb_mass) | 0.44；经验排序 | 刚体；无 E | 10–60 |
| 薄纸盒 | 21.5；v3 未列外部质量来源，经验估计 | 0.88；经验排序（背景：[silicone_friction](dataset_48_parameter_candidates_v3.md#silicone_friction)） | 刚体；无 E | 2–12 |
| 纸筒 | 19；v3 未列外部质量来源，经验估计 | 0.9；经验排序（背景：[silicone_friction](dataset_48_parameter_candidates_v3.md#silicone_friction)） | 刚体；无 E | 3–18 |
| 空薄塑料瓶 | 22.5；同类或密度参照：[pet_spec](dataset_48_parameter_candidates_v3.md#pet_spec) | 0.55；经验排序 | 刚体；无 E | 2–10 |
| 薄塑料餐盒 | 30；弱参照/经验：[container_case](dataset_48_parameter_candidates_v3.md#container_case) | 0.56；经验排序（背景：[silicone_glass](dataset_48_parameter_candidates_v3.md#silicone_glass)） | 刚体；无 E | 3–15 |
| 薄塑料杯 | 11.5；同类或密度参照：[plastic_cup](dataset_48_parameter_candidates_v3.md#plastic_cup) | 0.54；经验排序 | 刚体；无 E | 1–8 |
| 粗蛋卷 | 7.25；同类或密度参照：[wafer_spec](dataset_48_parameter_candidates_v3.md#wafer_spec) | 0.87；经验排序 | 刚体；无 E | 0.5–5 |
| 空冰淇淋脆筒 | 11；同类或密度参照：[wafer_spec](dataset_48_parameter_candidates_v3.md#wafer_spec) | 0.87；经验排序 | 刚体；无 E | 0.5–5 |
| 薄壁花盆 | 50；同类或密度参照：[pot_spec](dataset_48_parameter_candidates_v3.md#pot_spec) | 0.57；经验排序 | 刚体；无 E | 4–25 |

### 坚固物体

| 物体 | 质量 g / 资料 | 摩擦 μ / 资料 | 材料和形变容许值 | 人定损伤区间 N |
|---|---|---|---|---|
| 网球 | 57.5；同款/标准参照：[itf](dataset_48_parameter_candidates_v3.md#itf)、[ycb](dataset_48_parameter_candidates_v3.md#ycb) | 0.84；经验排序 | 刚体；无 E | 40–100 |
| 泡沫块 | 35；同类或密度参照：[ycb](dataset_48_parameter_candidates_v3.md#ycb) | 0.84；经验排序 | 刚体；E=60 仅背景（经验） | 30–100 |
| 番茄汤罐头 | 350；同款/标准参照：[ycb](dataset_48_parameter_candidates_v3.md#ycb) | 0.42；经验排序（背景：[silicone_friction](dataset_48_parameter_candidates_v3.md#silicone_friction)） | 刚体；无 E | 40–120 |
| 鹅蛋（横放） | 135；同类或密度参照：[goose_egg](dataset_48_parameter_candidates_v3.md#goose_egg)、[goose_specific](dataset_48_parameter_candidates_v3.md#goose_specific) | 0.55；经验排序 | 刚体；无 E | 15–60 |
| 金枪鱼罐头 | 175；同款/标准参照：[ycb](dataset_48_parameter_candidates_v3.md#ycb) | 0.42；经验排序（背景：[silicone_friction](dataset_48_parameter_candidates_v3.md#silicone_friction)） | 刚体；无 E | 40–120 |
| 小食品盒 | 95；同款/标准参照：[ycb](dataset_48_parameter_candidates_v3.md#ycb) | 0.86；经验排序 | 刚体；无 E | 8–35 |
| 木块 | 450；同类或密度参照：[wood_density](dataset_48_parameter_candidates_v3.md#wood_density) | 0.8；[相近实验锚点](https://link.springer.com/content/pdf/10.1007/s11012-023-01719-5.pdf#page=8) | 刚体；无 E | 40–120 |
| 塑料机器人玩具 | 75；v3 未列外部质量来源，经验估计 | 0.58；经验排序 | 刚体；无 E | 20–70 |
| 洗护瓶 | 175；弱参照/经验：[bottle](dataset_48_parameter_candidates_v3.md#bottle) | 0.57；经验排序 | 刚体；无 E | 15–60 |
| 金属文具盒 | 165；v3 未引用；原资产另有估计值，v9 未照搬 | 0.42；经验排序（背景：[silicone_friction](dataset_48_parameter_candidates_v3.md#silicone_friction)） | 刚体；无 E | 40–120 |
| 马克杯 | 150；同款/标准参照：[ycb](dataset_48_parameter_candidates_v3.md#ycb) | 0.42；经验排序（背景：[silicone_friction](dataset_48_parameter_candidates_v3.md#silicone_friction)） | 刚体；无 E | 40–120 |
| 笔筒 | 107.5；同类或密度参照：[pencil_holder](dataset_48_parameter_candidates_v3.md#pencil_holder) | 0.58；经验排序 | 刚体；无 E | 15–60 |

### 柔软可压缩

| 物体 | 质量 g / 资料 | 摩擦 μ / 资料 | 材料和形变容许值 | 人定损伤区间 N |
|---|---|---|---|---|
| 肉桂卷 | 27.5；同类或密度参照：[cinnamon](dataset_48_parameter_candidates_v3.md#cinnamon) | 0.88；经验排序 | E=100 经验；ν=0.35、τ=7.6% 借糕点 001 | 3–12 |
| 编织面包 | 26.5；v3 未列外部质量来源，经验估计 | 0.88；经验排序 | E=100 经验；ν=0.36、τ=8.6% 借糕点 003 | 3–12 |
| 凯撒面包 | 35；同类或密度参照：[kaiser](dataset_48_parameter_candidates_v3.md#kaiser)、[bread_catalog](dataset_48_parameter_candidates_v3.md#bread_catalog) | 0.88；经验排序 | E=100 经验；ν=0.37、τ=7.1% 借糕点 011 | 3–12 |
| 芝麻面包圈 | 22.5；v3 未列外部质量来源，经验估计 | 0.88；经验排序 | E=100 经验；ν=0.38、τ=10.7% 借糕点 005 | 3–12 |
| 厨房海绵 | 12；同类或密度参照：[sponge_spec](dataset_48_parameter_candidates_v3.md#sponge_spec) | 0.87；经验排序 | E=39 同类 PU 海绵实验（[foam_modulus](dataset_48_parameter_candidates_v3.md#foam_modulus)）；ν=0.25、τ=15% ν 按泡沫估；τ 经验 | 30–90 |
| 天然沐浴海绵 | 21.5；v3 未列外部质量来源，经验估计 | 0.85；经验排序 | E=45 经验；泡沫弱类比（[foam_modulus](dataset_48_parameter_candidates_v3.md#foam_modulus)）；ν=0.25、τ=15% ν 按泡沫类比；τ 经验 | 25–80 |
| 杯子蛋糕 | 72.5；弱参照/经验：[cake](dataset_48_parameter_candidates_v3.md#cake) | 0.88；经验排序 | E=85 经验；用户按面包调整；ν=0.37、τ=8.5% ν 借糕点 009；τ 由 6 个糕点取中位数 | 2–10 |
| 小毛绒兔 | 45；同类或密度参照：[plush](dataset_48_parameter_candidates_v3.md#plush) | 0.88；经验排序 | E=30 经验，无对应模量来源；ν=0.25、τ=15% ν、τ 按泡沫类比，无对应物体实测 | 60–180 |
| 橡胶鸭 | 45；同类或密度参照：[duck_spec](dataset_48_parameter_candidates_v3.md#duck_spec) | 0.95；经验排序 | E=100 经验，无对应模量来源；ν=0.45、τ=10% ν 按橡胶类比；τ 参考 SoftVTBench 几何体后估计 | 30–100 |
| 大果冻 | 68.5；同类或密度参照：[gel_density](dataset_48_parameter_candidates_v3.md#gel_density) | 0.35；经验排序 | E=35 经验；明胶弱类比（[gel_modulus](dataset_48_parameter_candidates_v3.md#gel_modulus)）；ν=0.45、τ=5% ν 按明胶类比；τ 经验 | 1–8 |
| 豆腐块 | 251；同类或密度参照：[tofu_density](dataset_48_parameter_candidates_v3.md#tofu_density) | 0.35；经验排序 | E=27 同类豆腐实验（[tofu_modulus](dataset_48_parameter_candidates_v3.md#tofu_modulus)）；ν=0.45、τ=5% ν 按明胶类比；τ 经验 | 0.5–8 |
| 软解压球 | 27.5；同类或密度参照：[soft_ball](dataset_48_parameter_candidates_v3.md#soft_ball) | 0.9；经验排序 | E=35 经验，无对应模量来源；ν=0.3、τ=12% ν、τ 经验；τ 参考 SoftVTBench 几何体 | 30–100 |

## 数据集资料与当前候选的差别

- **SoftVTBench**：原 16 个物体的旧软体采集曾分别将糕点 001/003/011/005 的 E、ν、ρ 借给肉桂卷、编织面包、凯撒面包、芝麻面包圈，且采样时对 E 和密度做随机扰动。旧损伤力阈值仍由项目公式生成。v9 将这四个面包的 E 统一为 **100 kPa**，不再是糕点原始 E；保留对应 ν 和 τ 的借用。杯子蛋糕 ν 借 009，τ=8.5% 是把六个糕点 τ 的中位数 8.45% 四舍五入，不是糕点 009 实测阈值。τ 是基于稳定抓取的形变统计，不是实际压坏阈值。见 [原软体采集代码](../risk_mvp/soft_collect.py) 和 [SoftVTBench 材料表](../configs/v1/softvtbench_materials.json)。
- **YCB**：网球、番茄汤罐、金枪鱼罐、小食品盒、马克杯等有 YCB/标准的质量参照；当前质量 57.5、350、175、95、150 g 是候选范围中点，并非均为原样本质量。泡沫块也有 YCB 质量背景，但当前 35 g 是候选值。新木块已缩放，不能直接沿用原 YCB 木块质量。其他 YCB 水果的外观来源也不能自动证明其摩擦或损伤力来自 YCB。
- **projectsim**：原始餐盒和文具盒 USD 有质量、摩擦、碰撞和关节。其原记录总质量约 72.3 g / 131.1 g，标注为 VLM 分件估计；文具盒静/动摩擦 0.6 / 0.45 来自材料表。v9 为 30 g / 165 g 与接触摩擦 0.56 / 0.42，不是直接照搬；餐盒外形还经过缩放。见 [资产筛查记录](dataset_48_asset_screening.md)。
- **文献而非数据集**：厨房海绵 E=39 kPa、豆腐 E=27 kPa 分别近似相应样本的压缩实验；物种、工况和数值实现仍未与当前模型标定。草莓、桃、苹果、猕猴桃、梨、番茄、彩椒有实物 E 背景值，但在当前 36 刚体代理下不生效。

## 优先核查

1. 先核查可能用于后续训练或评估标签的 48 个虚拟损伤力范围，以及 7 个非糕点软体的经验 τ；不要把它们称为实测破坏阈值。目前 AG 冒烟使用 τ，未使用 v9 的损伤力区间。
2. E 缺少对应实测依据的软体优先关注天然沐浴海绵、杯子蛋糕、小毛绒兔、橡胶鸭、大果冻、软解压球；4 种面包的 100 kPa 也是人为统一值，尽管有同类面包或 SoftVTBench 背景。厨房海绵和豆腐 E 有近似实验但未校准。
3. 摩擦点值需要与真实手指接触匹配；玻璃、苹果、木块有较近锚点，其他均主要靠排序/类比。旧采集的摩擦是否生效有 reset 疑点，不能把旧记录作为真实 XHand 标定。
4. 特别复核果冻：v9 的 68.5 g 是按约 66 cm³ 的壳状候选体网格推算，AG 现有重建仍非可靠的完整实心果冻；之前另有约 218 g 的实心诊断假设，两者不要混用。草莓 43 g 也超出早期 12–35 g 资料范围；质量 B/A 标签不是该点值已经被证实。
5. AG 的 `soft48.py` 当前直接把 v9 μ 传为 FEM 摩擦、手部耦合摩擦为 0.8，实际接触组合按平方根规则计算；豆腐名义 0.35 对应约 0.529。τ 作为 `broke` 判据，48 项力区间不等于当前 AG 标签。先确认实现路径，再讨论参数是否生效。
