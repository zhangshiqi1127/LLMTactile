# 48 物体扩充：资产检索与下载清单

日期：2026-12-08。**本清单为第一轮下载记录，外观与新下载资产的更新以 [第二轮筛查清单](dataset_48_asset_screening.md) 为准。**范围：现有 16 个之外的 32 个候选；这里只完成资产检索、下载和文件读取检查，没有开展抓取、软体或真实物理标定实验。

下载目录：`risk_mvp/assets/expansion_48/`。该目录被 `.gitignore` 忽略，仅在当前机器上，不随普通 Git 提交或推送。各源文件保留原始格式；根目录 `SHA256SUMS.txt` 记录各文件哈希。**下载成功不等于通过物理或抓取验收，也不表示已经加入训练集。**

状态：

- **已下载**：本轮取得几何；未经 Genesis 导入和实际抓取检查。
- **本地已有**：本轮未下载，指向项目此前已有文件；用途及许可仍须核查。
- **近似候选**：下载的是组合场景或不同物体，尚不能等同于目标。
- **待找**：本轮未取得可确认合适的独立模型。

## 局部易损（8）

| 物体 | 状态及本地路径 | 来源、参数和限制 |
|---|---|---|
| 香蕉 | 已下载 `ycb/011_banana/google_16k/textured.obj` | [YCB](https://ycb-benchmarks.s3.amazonaws.com/index.html)，包围盒约 109×178×37 mm；需确认可抓姿态。YCB 的水果可能是仿真水果，不可继承为真实果肉力学参数。 |
| 苹果 | 已下载 `ycb/013_apple/google_16k/textured.obj` | YCB，约 75×75×72 mm；仅外形，压伤属性需另外定义和校准。 |
| 橙子 | 已下载 `ycb/017_orange/google_16k/textured.obj` | YCB，约 72×74×71 mm；局部弱区不是模型实测属性。 |
| 猕猴桃 | 已下载 `objaverse/kiwi/source.glb` | [Arkify 3D 的扫描模型](https://sketchfab.com/3d-models/kiwi-3d-fruit-scan-1036f14d921d4af0a4bab068d85d7344)，CC BY；原始坐标尺度不可信，须用实物尺寸标定。 |
| 梨 | 已下载 `ycb/016_pear/google_16k/textured.obj` | YCB，约 67×101×66 mm；需核对抓取姿态。 |
| 番茄 | 已下载 `objaverse/tomato/source.glb` | [Frank McMains 的扫描模型](https://sketchfab.com/3d-models/tomato-6b98ff028e984cbe821d8c6e58fb632b)，CC BY；须标定尺度，无损伤测量。 |
| 茄子 | 已下载 `grab3d/eggplant/source.glb` 和 `objaverse/eggplant_poly/source.glb` | [Grab3D](https://grab3d.com/models/food/eggplant/) 页面标明 CC0、风格化，约 213×76×77 mm；[Poly by Google 的模型](https://sketchfab.com/3d-models/2a3c480e033244578c3bff0fdf9d39dd)为 CC BY，原始尺度待核查。均无实测物理参数。 |
| 彩椒 | 已下载 `objaverse/bell_pepper/source.glb` | [luizgu3d](https://sketchfab.com/3d-models/bell-pepper-4165035b2cb74c50ba36f26f366e8190)，CC BY；原始文件是含砧板、刀及多个彩椒的组合场景；已拆出单个青椒 `derived_isolated.glb`，须标定尺度，无实测损伤参数。 |

## 薄壁与脆弱结构（8）

| 物体 | 状态及本地路径 | 来源、参数和限制 |
|---|---|---|
| 薄纸盒 | 近似候选 `gso/Crayola_Crayons_24_count/` 和 `objaverse/package_box/source.glb` | [Google Scanned Objects / Kubric](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/) 蜡笔盒约 74×30×117 mm，含碰撞网格但尚未确认空盒薄壁；[Package Box](https://sketchfab.com/3d-models/78440f26dbb64b9ea0edf1a218ab8090) 为 CC BY 几何候选，形态、尺寸和材质均待核查。 |
| 纸筒 | 待找 | 未确认可下载、尺寸合适的独立资产；可继续寻找或依据实物测量建模。 |
| 空薄塑料瓶 | 已下载视觉候选 `objaverse/water_bottle/source.glb` | [denzmoon](https://sketchfab.com/3d-models/mineral-water-drink-plastic-bottle-578577e4e6584b58b1072ab9aa40314d)，CC BY；未确认壁厚、空瓶尺寸或可屈曲性，需尺度校准。 |
| 薄塑料餐盒 | 待找 | 新增两个 [projectsim](dataset_48_asset_screening.md) 餐盒 USD 候选，但较大，待兼容与抓取验证。 |
| 薄塑料杯 | 已下载 `objaverse/plastic_cup/source.glb`；本地已有 YCB 候选 `risk_mvp/assets/ycb/065-a_cups/google_16k/textured.obj` 或 `065-d_cups` | [Ridged Plastic Cup](https://sketchfab.com/3d-models/9770e5a091e94eee9636b5284f8d3e4f) 为 CC BY，仅确认名称及下载，形态、尺寸和薄壁属性待核查；YCB 为已有杯子几何。 |
| 粗蛋卷／酥卷 | 待找；组合模型线索 `grab3d/milkshake-glass/source.glb` | [Milkshake Glass](https://grab3d.com/models/food/milkshake-glass/) 页面标 CC0，但奶昔场景中仅含威化卷装饰，不是已分离的目标模型；体积和可抓性未知。 |
| 空冰淇淋脆筒 | 近似候选 `grab3d/ice-cream-cone/source.glb` | [Ice Cream Cone](https://grab3d.com/models/food/ice-cream-cone/) 页面标 CC0；包含冰淇淋，不能直接当作空脆筒；需先检查能否分离。 |
| 大号膨化玉米棒 | 待找 | 未取得可信的独立开源模型，也未核实实物尺寸。 |

## 坚固物体（8）

| 物体 | 状态及本地路径 | 来源、参数和限制 |
|---|---|---|
| 金枪鱼罐头 | 已下载 `ycb/007_tuna_fish_can/google_16k/textured.obj` | YCB，约 86×86×34 mm；高度较低，需确认手指可达。 |
| 小食品盒 | 已下载 `ycb/009_gelatin_box/google_16k/textured.obj` | YCB，约 89×101×30 mm；较薄，需检查姿态。 |
| 木块 | 已下载 `ycb/036_wood_block/google_16k/textured.obj` | YCB，约 104×104×206 mm；原尺寸可能过大，不能默认通过。 |
| 塑料玩具 | 已下载 `gso/Great_Dinos_Triceratops_Toy/` | GSO/Kubric，约 70×46×79 mm；含视觉、碰撞网格；**实际外观是绿色机器人，与恐龙文件名不符**。 |
| 小型洗护瓶 | 已下载 `gso/Perricone_MD_Hypoallergenic_Gentle_Cleanser/` | GSO/Kubric，约 84×66×156 mm；有碰撞网格，**实际外观为方盒，与洗护瓶文件名不符**。 |
| 金属小盒 | 待找 | `gso/Beta_Glucan/` 是瓶装保健品，不应冒充金属盒，可作为额外替代候选。 |
| 马克杯 | 已下载 `ycb/025_mug/google_16k/textured.obj` | YCB，包围盒约 117×93×81 mm；杯把、碰撞形状和可抓部位需核查。 |
| 笔筒 | 已下载视觉候选 `objaverse/pencil_holder/source.glb` | [janexx](https://sketchfab.com/3d-models/pens-with-pencil-holder-desk-props-1f33e40c27fe451e9efda612c69010ae)，CC BY；包含笔和笔筒；已拆出独立笔筒 `derived_isolated.glb`，原始尺度未标定。`gso/Ecoforms_Plant_Pot_GP9_SAND/` 是花盆，不是笔筒，仅形状备选。 |

## 柔软可压缩（8）

| 物体 | 状态及本地路径 | 来源、参数和限制 |
|---|---|---|
| 方块软体 | 本地已有 `configs/v1/softvt_shapes/soft_stw_cube_hq.obj` | 项目此前根据 SoftVTBench 演示初始节点重建的外表面，不能等同原始 FEM 资产或真实海绵。 |
| 长方块软体 | 本地已有 `configs/v1/softvt_shapes/soft_stw_cuboid_hq.obj` | 同上；需确认纹理、具体形态和真实对应物。 |
| 圆柱软体 | 本地已有 `configs/v1/softvt_shapes/soft_stw_cylinder_hq.obj` | 同上；当前项目代码另有程序生成的圆柱形状。 |
| 软球 | 本地已有 `configs/v1/softvt_shapes/soft_stw_sphere_hq.obj` | 同上；项目代码另有程序生成球体。 |
| 熊猫形糕点 | 本地已有 `configs/v1/softvt_shapes/soft_pastry002.obj` | 演示节点近似表面；项目记录的 SoftVTBench 材料名义值 E=25 kPa、ν=0.30、ρ=180 kg/m³；不代表真实食物实测。 |
| 南瓜形糕点 | 本地已有 `configs/v1/softvt_shapes/soft_pastry010.obj` | 演示节点近似表面；项目记录的名义值 E=220 kPa、ν=0.36、ρ=380 kg/m³；注意与 Semmel 使用同一材料来源，但几何不同。 |
| 黄瓜形软体 | 待找 | [DefGraspSim](https://github.com/NVlabs/DefGraspSim) 提供软体研究代码和下载指引；官方脚本指向的 Google Drive 文件本次请求重定向至登录页，未获得资产；未验证具体黄瓜文件或许可。 |
| 土豆形软体 | 待找 | 同上。不要把一般土豆的真实物性称作“柔软海绵”。 |

`risk_mvp/assets/expansion_48/ycb/026_sponge/google_16k/textured.obj` 为本轮下载的 YCB 海绵**表面几何**，不是现成经过校准的 FEM 软体。材料和体网格需另行建立。

### SoftVTBench 许可与来源状态

此前项目的 `softvt_shapes` 自述为从演示初始节点生成的**凸包表面**，并非原始软体网格；项目中的 `configs/v1/softvtbench_materials.json` 记录部分糕点名义参数。旧项目纹理说明和资产许可需要重新核查，不能假设其可自由分发。

本次实测 Hugging Face 主库 `Arthur12137/SoftVTBench` 根目录只有四个演示目录；`Arthur12137/SoftVTBench-archive` 有 `soft-assets` 和 `eval-assets`，但对应 [`ASSET_TERMS.md`](https://huggingface.co/datasets/Arthur12137/SoftVTBench-archive/blob/main/soft-assets/ASSET_TERMS.md) 明确写明在权利依据补全前不要下载、镜像或再分发该目录。因此本次**没有下载这两个受限目录的模型文件**。先前答复中把官方存在资产目录等同于允许下载的表述需要更正。

## 其他资源与物理参数

- [YCB 官方清单](https://ycb-benchmarks.s3.amazonaws.com/index.html)：本次下载香蕉、苹果、梨、橙子、金枪鱼罐头、果冻盒、马克杯、木块、海绵和芥末瓶共 10 个 16k 模型。芥末瓶和海绵为额外备选。YCB 官方数据许可 CC BY 4.0；参考质量见[原始物体表](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/Archive/EECS-2016-142.pdf)，不能视为对应新鲜食品的真实质量、摩擦或损坏阈值。
- [GSO 原始说明](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)和 [Kubric](https://github.com/google-research/kubric)：1,033 项清单来自 `https://storage.googleapis.com/kubric-public/assets/GSO/GSO.json`。已下载 5 项，含原始档案哈希、清单元数据、视觉网格、碰撞网格和 URDF。**Kubric 清单标示 CC BY-SA 4.0**，使用前按各资产记录核对；URDF 质量多为几何推算值，量级甚至低于 1 g，不能作为实测质量直接使用。
- [Objaverse](https://objaverse.allenai.org/)：已下载猕猴桃、番茄、彩椒、塑料瓶、笔筒、塑料杯、茄子和包装盒各 1 个；每个 `metadata.json` 保存作者、原始链接、许可和 SHA-256。GLB 原始尺度差异极大，导入前必须用实际尺寸校准；没有对应实测摩擦、弹性或损伤参数。
- [Grab3D](https://grab3d.com/models/food/eggplant/)：已下载茄子、组合脆筒和组合奶昔各 1 个，页面标示 CC0；后两者是组合、风格化视觉候选，不是可直接使用的单独蛋卷或空脆筒。
- [Squash 论文](https://arxiv.org/abs/2610.11221)：报告 270 个果蔬实例的扫描及质量、弹性、摩擦测量；本次访问项目库页面未找到可核实的独立下载入口，未下载，不声称参数或资产可直接复用。
- [DeformableGym](https://github.com/dfki-ric/deformable_gym)：已下载 `deformable_gym/pillow_small/` 的 VTK、Gmsh 体网格、源码与 BSD-3-Clause 许可，作为软体**备选资源**。原始模型约 33×36×9 cm，对 XHand 过大；转换和抓取均未验证。源码中 `PillowSmall` 示例设置 E=10 kPa、ν=0.2、质量 0.1 kg、摩擦系数 1.5；另一个示例设置不同，这些是仿真设置，不是已验证的真实物性或破坏阈值。
- [PokeFlex](https://pokeflex-dataset.github.io/)：18 个真实软物体的多模态数据，项目页列出质量、尺寸及按压估计刚度，可作为物理信息线索；这些刚度值不等于杨氏模量或损坏阈值。数据获取要求机构邮箱申请，且只许可非商业学术用途、禁止再分发；本次未申请或下载。若考虑作为资产，应先核对其条款与项目用途。
- [RFW-S](https://sjijs.github.io/RFW-S_website/)：公布的软体资源覆盖海绵、织物等多个类别，但其页面标示代码和数据集尚未开放；作为未来线索，不视作已获得资产。

## 文件检查与后续

- 10 个 YCB OBJ 均可由 `trimesh` 读取，含纹理坐标；检查时未对网格进行修复或仿真。多个模型原始表面不闭合，这不单独说明刚体碰撞不可用，但软体体网格要特别检查。
- 下载的 GLB 仅校验了文件头及部分几何读取；不能据此认定外观准确、几何闭合、碰撞合理或适合 XHand。
- 开源几何、已设物理参数、真实测量和真实损坏标签是不同层级。后续应先确定可抓尺寸及候选来源，再单独决定模型处理、材料标定、数据划分和实验安排。
