# 100 件 XHand 抓取物体

[图册](index.html) · [新增物体与手等比例对照](size_check.webp) · [参数表](simulation.csv) · [文件路径](manifest.json) · [作者和许可](credits.html)

原 [52 件](../52/README.md) 加上 [12 月 25 日实物批次](../phone_1225/manifest.json) 的 33 件，再补充 15 件仿真资产。草莓在两份旧清单中是同一次更新，只保留编号 012_strawberry。60 件手机来源、40 件仿真来源。原有训练、测试划分保持不变。总表的 model 记录当前配置，原实物批次的刚体近似和空缺未修改。

## 新增物体

|物体|来源|代表夹宽 mm|质量 g|接触 μ|E kPa|ν|
|---|---|---:|---:|---:|---:|---:|
|[伸缩卷尺](simulation/ss_tape_measure.json)|SimSure-100K|45.5|134.94|0.453|—|—|
|[手摇卷笔器](simulation/ss_pencil_sharpener.json)|SimSure-100K|48.9|96.37|0.453|—|—|
|[胶片相机](simulation/ss_film_camera.json)|SimSure-100K|43.1|143.04|0.421|—|—|
|[双铃闹钟](simulation/ss_alarm_clock.json)|SimSure-100K|53.5|149.82|0.453|—|—|
|[撒盐瓶](simulation/ss_salt_shaker.json)|SimSure-100K|39.6|77.92|0.453|—|—|
|[鲁班锁](simulation/ss_burr_puzzle.json)|SimSure-100K|47.9|182.84|0.600|—|—|
|[三阶魔方](simulation/ycb_rubiks_cube.json)|YCB|57.4|89.00|0.453|—|—|
|[泡沫砖](simulation/ycb_foam_brick.json)|YCB|51.6|28.00|0.600|870.0|0.45|
|[杨桃](simulation/sq_star_fruit.json)|Squash|55.3|89.55|0.274|199.4|0.33|
|[洋蓟](simulation/sq_artichoke.json)|Squash|79.5|108.17|0.717|51.6|0.295|
|[牛油果](simulation/sq_avocado.json)|Squash|75.8|210.18|1.593|87.2|0.33|
|[芒果](simulation/sq_mango.json)|Squash|74.1|281.69|1.146|116.2|0.33|
|[白土豆](simulation/sq_white_potato.json)|Squash|71.5|231.09|0.630|265.0|0.45|
|[洋葱](simulation/sq_onion.json)|Squash|68.6|169.40|1.246|249.8|0.295|
|[芜菁](simulation/sq_turnip.json)|Squash|78.3|187.96|0.517|188.3|0.45|

7 件刚体，8 件 FEM 软体。损伤力没有依据，新增项统一留空。表格四舍五入，计算使用 JSON 中的值。

### 如何筛选尺寸

- 保留源模型的米制尺寸。项目的标准捏取模板对应 45 mm 方块。用 XHand 右手 URDF 和捏取模板计算拇指、食指末节碰撞网格在闭合方向的投影间距，张开约 123.9 mm，闭合约 31.9 mm。这两个数只描述两个姿态的投影。
- 本批采用保守筛选，主体至少 35 mm 厚，最长边不超过约 150 mm（网格容差 1 mm），质量 25–350 g。每件至少两条局部宽度在 38–82 mm，且与上述投影端点相隔 5 mm 以上。界限是筛选假设。
- SimSure 取原始 Robotiq 2F-85 整物抓取记录中的宽度。其他物体取放置姿态下 40%、50%、60% 高度截面沿 Y 方向的宽度。代表值为通过筛选的宽度中位数，所有原始值见清单 screen。鲁班锁须夹相交的木条，卷尺须避开尺带。外形尺寸与局部宽度可以差很多。
- 尚未进行 XHand 动态抓取。间距不能验证进手路径、稳定支撑、摩擦与碰撞。图册中与物体并排的手为零角度，标尺为 50 mm。

### 参数依据

**SimSure**　从 [SimSure-100K](https://huggingface.co/datasets/3dailab/SimSure-100K/tree/9a2b7fd82e05dea1db0a3d234f93b76cef29319e) 读取部件、质量、惯量和原始夹爪记录，按配准矩阵恢复 [Objaverse](https://huggingface.co/datasets/allenai/objaverse) 外观。锁定在零位，按平行轴定理合成惯量。修正卷尺上下朝向，同步旋转所有几何、惯量、质心及抓取位姿。保留原凸碰撞部件，按并集体积换算的密度只适用于此代理，部分物体空心或仅建了壳。重建刚体应优先使用显式质量和惯量。卷笔器和相机的部分源碰撞体有加厚，边界与可视模型最多相差约 3.3 mm。

六件的源 interaction_profile 都将 μ 标为默认值 1.0。保留原值及源抓取记录，使用以下可追溯的接触先验。换用这些参数后不继承源夹爪的成功结论。

- 卷尺、卷笔器、闹钟、撒盐瓶及魔方按塑料主体，用[鼠标、固体胶、订书机、充电器和肥皂盒](../phone_1225/parameters.csv)五组可重复食指滑动数据的中位数。金属相机采用[金属文具盒](../52/simulation/new_22.json)，木质鲁班锁采用[木块](../52/simulation/new_19.json)。实际接触到胶面、皮套或金属盖时会有偏差。
- [YCB](https://ycb-benchmarks.s3.amazonaws.com/index.html) 提供纹理和网格。魔方质量参考[同尺寸商品净重](https://cuboss.com/shop/rubiks-cube-original/)。泡沫砖质量取 [YCB 清单](https://www.ycbbenchmarks.com/wp-content/uploads/2015/09/object-list-Sheet1.pdf)，μ 取 [PRL 同款模型](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/ycbv/foam_brick)。弹性采用 [EVA 泡沫模型表 2](https://journal.formosapublisher.org/index.php/fjcis/article/view/16645/17308) 类比，在小应变下按 G = 2(C₁₀ + C₀₁)，E = 2G(1 + ν) 换算。C₁₀ 和 C₀₁ 分别为 0.12 和 0.03 MPa。该文模型密度 120 kg/m³，所选泡沫砖约 151 kg/m³，材质未经核实。
- 七件果蔬取 [Squash 的扫描、仿真网格及类统计](https://cave.cs.columbia.edu/repository/Squash/downloads)。[原表](../../docs/squash_class_properties_v1.csv) 的 E_kPa 乘 1000 写入 Pa，mu_amontons 来自[与 GelSight Mini 指垫接触时的临界滑移](https://cave.cs.columbia.edu/repository/Squash/acquisition)，只作 XHand 接触先验。质量按类表观密度乘所选封闭网格体积计算。杨桃估计 89.55 g，略低于类第 5 百分位 89.75 g，保留计算值。每类的质量和 E 分位区间见 identification。
- ν 作为材料假设。土豆采用[切割模型表 I](https://faculty.sites.iastate.edu/jia/files/inline-files/IROS19.pdf#page=5) 的 0.45，芜菁沿用。洋葱采用[压缩研究](https://scialert.net/fulltext/?doi=ajps.2002.376.378) 0.15–0.44 的中点，洋蓟按分层结构类比。牛油果取 [Hass 压缩研究](https://doi.org/10.1080/15538362.2020.1835602) 表 4 中 UF 组的初始值 0.33，芒果和杨桃按果肉类比。未做逐件泊松比测量。

所有 μ 都是单一等效接触值。没有独立测定桌面摩擦或动静摩擦之差。沿用仓库 FEM 耦合换算方式，物体 friction_mu 设为 μ²/0.8，手端为 0.8。

## 复现与使用

仓库包含索引、参数、代码和预览。原始数据及完整派生模型按源站条件下载到本地。首次需联网，源文件经 SHA-256 校验。用仓库现有 Python 环境，从项目根目录执行。仅恢复新增 15 件可用第一行，若已有原 85 件资产及本地快照，可直接用第二行生成完整包。

```bash
.venv/bin/python dataset_release/100/build.py --new-only
.venv/bin/python dataset_release/100/build.py --zip
```

仅处理一件时在脚本后加 ID，例如 `ss_tape_measure`。已有全部资产时，用 `--index-only --zip` 重新打包。默认并发 3，可用 `--jobs 1` 降低内存。环境在 Python 3.12、trimesh 4.12.2、MuJoCo 3.10.0、DracoPy 2.2.0、manifold3d 4.0.0、CoACD 1.0.11、TetGen 0.8.2、PyMeshLab 2025.7.post1 下验证。另用仓库图像处理依赖及 Noto CJK 字体。

- 本地解压 `outputs/dataset_100.zip` 后从 `dataset_release/100/index.html` 浏览全部物体，或从同目录 `interactive.html` 旋转新增物体。压缩包保留相对路径，重新生成需要本项目代码。
- [清单](manifest.json) 和 [CSV](simulation.csv) 中的资产路径相对仓库或解压根目录。每件新增物体单独放在 `dataset_release/100/assets/<id>/`。配置内 geometry 路径相对所在 JSON。长度用米，质量用千克，CSV 表头另注单位。
- visual.glb 为 Y 向上，visual.obj 为 Z 向上，后者使用合并贴图。surface.obj 为仿真表面，SimSure 刚体由多个封闭凸体构成，应按 hulls.npz 分部碰撞。rigid.xml 为可独立加载的 MuJoCo 刚体版本，包含纹理和显式惯量。软物体在此文件中也按刚体近似。
- genesis.json 提供项目的仿真设置。FEM 使用 fem.npz，字段为 vertices_m 和 tetrahedra。资产目录与训练分组独立，本次未改训练加载器。执行 `.venv/bin/python -m pytest -q dataset_release/100/test_catalog.py` 可核对清单、材料换算与本地模型。
