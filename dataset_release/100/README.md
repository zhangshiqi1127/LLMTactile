# 101 件 XHand 抓取物体

[图册](index.html) · [新增物体与手等比例对照](size_check.webp) · [参数表](simulation_all.csv) · [文件路径](manifest.json) · [作者和许可](credits.html)

12 月 31 日新增 [铝箔蛋挞模具](assets/egg_tart_mold/)，编号 `egg_tart_mold`。全量清单和 [101 件参数表](simulation_all.csv) 含 61 件手机重建、40 件仿真资产。为保持旧实验可复现，[原 100 件基准表](simulation.csv) 继续供 98、99、100 件固定分组读取。新增物体暂未分入训练或测试。

- [GLB 模型](assets/egg_tart_mold/asset/egg_tart_mold.glb) · [物理参数](assets/egg_tart_mold/asset/physics.json) · [仿真配置](assets/egg_tart_mold/asset/genesis.json) · [离线预览](assets/egg_tart_mold/viewer.html) · [实物按压与滑动记录摘要](assets/egg_tart_mold/physics.html)
- 模具按刚体处理，质量 0.41 g，食指滑动 μ 约 0.616。7 组往返中 3 组通过筛选，接触点有遮挡。倒扣按底面，首次可辨形变即计损伤，单区域建议阈值 0.20 N，敏感性范围 0.10–0.45 N。仅有一次按压，未标定侧壁和卷边。推荐值存于 `identification.damage_review.recommended_N` 和全量表的 `damage_recommended_N`，其他物体未指定时留空。刚体配置本身不执行损伤判定。

鸡蛋使用[固定托座](../fixtures/egg/base.glb)，托座不计入物体总数。在 `scene.build` 之前调用 [add_egg_on_stand](../../risk_mvp/egg_stand.py) 创建两个独立物体，仅将鸡蛋作为抓取目标。坐标单位为米，原点在托座底面中心。鸡蛋钝端朝下，底部嵌入托口约 7.8 mm。托座尺寸为估计值，接触摩擦未标定。可用 `python -m risk_mvp.egg_stand` 导出双节点预览。

```python
from risk_mvp.egg_stand import add_egg_on_stand

fixture, egg = add_egg_on_stand(scene, origin=(x, y, table_z))
```

12 月 29 日改用[石榴](index.html#sq_pomegranate)替换泡沫砖。保留 70 件训练和 30 件留出的分组，石榴接替原训练名额。三只透明水瓶仍属留出组。此前的整手实验使用旧清单，不能把旧成绩记在新资产上。新实验应重新准备网格和输入，不可复用旧版本冻结的缓存。

12 月 28 日用 [透明软杯](../phone_1225/index.html#soft_cup) 替换浴花。原有的薄塑料杯 `new_13` 仍保留。两只杯子的尺寸、质量和抗侧压能力不同。

原 [52 件](../52/README.md) 加上 [12 月 25 日实物批次](../phone_1225/manifest.json) 的 33 件，再补充 15 件仿真资产和 1 件蛋挞模具。草莓在两份旧清单中是同一次更新，只保留编号 012_strawberry。原 52 件的分组不变。总表含 70 件刚体和 31 件 FEM 软体，101 件都已填写质量、密度、摩擦及损伤情景。软体另有等效 E 和假设 ν。参数齐备不代表已通过整手抓取验证。

仓库的 `docs_progress/index.html#dataset-100` 展示全部 101 件与 XHand 的等比例对照，卡片和参数表同步筛选。点「本批新增」查看新增的 34 件实物和 15 件仿真资产。已备齐本地模型时，运行 `.venv/bin/python dataset_release/100/build.py --index-only` 同步进度页、图册与参数。沿用前 52 件的 1100 像素/米正交比例，薄件选择更容易看清大面的视角，透明件的显示是近似效果。

## 训练机准备

更新到 GitHub 的 `main` 后，用项目 Python 环境在仓库根目录运行。第一行补齐缺失文件并检查，后续可单独用第二行离线检查。

```bash
.venv/bin/python dataset_release/100/restore.py
.venv/bin/python dataset_release/100/restore.py --check
```

|件数|模型来源|恢复方式|
|---:|---|---|
|57|蛋挞模具、原有 46 件和补入的 9 件 SimSure、1 件 YCB|随 Git 检出，见[署名和许可](credits.html)|
|39|[历史资产包](../51/dataset_51_assets_parameters_v1.zip)|优先读本机 Git LFS 文件。若只有指针或文件不存在，自动从 GitHub 下载约 389 MiB，校验后只提取当前清单引用的 210 个文件|
|5|[Squash](https://cave.cs.columbia.edu/repository/Squash/downloads) 的石榴、芒果、白土豆、火龙果和柿子|未确认模型再分发授权，首次按需从原站下载并在本地生成视觉、碰撞和 FEM 文件|

若 Git LFS 下载阻塞首次克隆，可用 `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/zhangshiqi1127/LLMTactile.git` 后再执行恢复。脚本只补缺，不覆盖已有文件，不改参数和分组，也不启动训练。它检查 100 件物体的 820 个清单路径，并核对历史包提取文件和新增 15 件模型的 SHA-256。若提示文件不一致，先核对本地修改及下方依赖版本，保留需要的修改后再移走冲突文件并重试。

如果训练环境缺少重建依赖，可以用单独的 Python 3.12 环境恢复文件。两个环境共用仓库目录，训练环境无须安装这些包。

```bash
python3.12 -m venv outputs/.venv-restore
outputs/.venv-restore/bin/python -m pip install -r dataset_release/100/requirements-restore.txt
outputs/.venv-restore/bin/python dataset_release/100/restore.py
```

## 新增仿真来源物体

|物体|来源|代表夹宽 mm|质量 g|接触 μ|E kPa|ν|
|---|---|---:|---:|---:|---:|---:|
|[伸缩卷尺](simulation/ss_tape_measure.json)|SimSure-100K|45.5|134.94|0.453|—|—|
|[手摇卷笔器](simulation/ss_pencil_sharpener.json)|SimSure-100K|48.9|96.37|0.453|—|—|
|[胶片相机](simulation/ss_film_camera.json)|SimSure-100K|43.1|143.04|0.421|—|—|
|[双铃闹钟](simulation/ss_alarm_clock.json)|SimSure-100K|53.5|149.82|0.453|—|—|
|[撒盐瓶](simulation/ss_salt_shaker.json)|SimSure-100K|39.6|77.92|0.453|—|—|
|[鲁班锁](simulation/ss_burr_puzzle.json)|SimSure-100K|47.9|182.84|0.600|—|—|
|[三阶魔方](simulation/ycb_rubiks_cube.json)|YCB|57.4|89.00|0.453|—|—|
|[石榴](simulation/sq_pomegranate.json)|Squash|78.5|333.32|1.776|192.5|0.33|
|[糖果铁盒](simulation/ss_candy_tin.json)|SimSure-100K|38.5|94.88|0.421|—|—|
|[杯装酸奶](simulation/ss_yogurt.json)|SimSure-100K|74.4|225.78|0.453|—|—|
|[电脑摄像头](simulation/ss_webcam.json)|SimSure-100K|54.7|180.10|0.453|—|—|
|[芒果](simulation/sq_mango.json)|Squash|74.1|281.69|1.146|116.2|0.33|
|[白土豆](simulation/sq_white_potato.json)|Squash|71.5|231.09|0.630|265.0|0.45|
|[火龙果](simulation/sq_dragon_fruit.json)|Squash|77.5|332.90|1.123|99.3|0.33|
|[柿子](simulation/sq_persimmon.json)|Squash|72.7|200.27|0.678|174.5|0.33|

10 件刚体，5 件 FEM 软体。损伤力按下文的仿真情景设置。表格四舍五入，计算使用 JSON 中的值。

### 新增实物软体

[五件实物的按压对照](../phone_1225/press.html) · [实测行程、模型和敏感性](../phone_1225/press.json) · [方法与局限](../phone_1225/README.md#食指按压)

`1228_press_index` 每件前两轮拟合，第三轮检查。月饼托和枣糕的分轮 E 差异超过两倍，建议用分轮值检查仿真对刚度的敏感性。[透明软杯](../phone_1225/press.html#soft_cup) 另用 `1228_press_index_1` 第 1、3 轮侧压拟合，第 4 轮行程误差 2.60 mm。其 10.45 MPa 为当前薄壳网格的等效初值。ν 为假设范围中点，损伤力为单接触区域估计，均未独立测量。

五件均用总表 `settings` 指向的 `proxy_genesis.json` 配合该目录的 `candidate_tets.npz` 和 `press_proxy.ply`。总表密度对应力学网格，保留实测质量。完整表面密度另见 `physics.json`。原有训练和测试清单未更改。

### 损伤力初估和微调

[损伤力排序与微调](damage-ranking.html) · [相同区间并排对照](damage-ranking.md) · [首轮调整前后与判断依据](damage-review-1227.md)

默认按区间中点升序，绿色粗体标出新增的 48 件。原有 52 件和蛋挞模具可点击「依据」查看判据和限制。选择「微调」可修改上下限并查看新排名。页面改动只在当前会话生效，关闭前请导出 CSV。导出始终包含全部 48 件，不受筛选影响。

[48 件可编辑初估表](damage_priors.csv) 含 33 件手机物体和 15 件仿真物体。连同原 52 件和单独估计的蛋挞模具，101 件均有力阈值区间。替换的草莓仍沿用原 2–10 N。

- 在表中改 `damage_low_N`、`damage_high_N` 两列，单位 N，下限应大于零且低于上限。保留物体编号和名称。改判据或依据时一并改 `criterion`、`notes`。本地已有全部资产时，执行 `.venv/bin/python dataset_release/100/build.py --index-only --zip` 同步两批发布配置、图册及百件压缩包，无需重建网格。缺少新增的 15 件模型时，先运行文末的 `--new-only`。
- 区域判定时，只累加同一区域的法向力。按项目的[损伤判定](../../risk_mvp/damage.py)默认连续 3 个物理步超过给定阈值才判损伤。上下限给出仿真阈值的候选范围，不能解释为安全载荷或实测置信区间。新增 10 件 FEM 的力值供使用力判据时参考，未换算为形变阈值。此处仅更新资产配置，不启用损伤判定。
- `reference_ids` 以竖线分隔，对应[原 52 件参数](../52/simulation.csv)，用于比较材质、结构和损伤方式。区间根据接触部位与支撑条件调整。假设透明瓶均拧紧瓶盖，夹在瓶身中段。两个肥皂盒都按合盖夹侧壁估计，内皂与夹点之间的间隙未知，共用损伤区间。质量和惯量分别保留。
- 鸡蛋与饼干参照其他样品的[整蛋横向压缩试验](https://www.international-agrophysics.org/pdf-106440-37284?filename=Influence+of+hen+egg.pdf#page=5)和[饼干三点弯曲试验](https://documents.thermofisher.com/TFS-Assets/MSD/Application-Notes/crunchiness-biscuits-texture-analysis-rheometer-en-v293.pdf#page=4)。滑动载荷仅用于检查量级。火龙果另参考项目[果蔬记录](../../docs/dataset_48_source_reconstruction_v7.md)。
- 48 件均在配置的 `identification.damage_force_N` 写入上下限，在 `damage_review` 中记录依据及 `measured=false`。不确定性较大，尤其注意蛋壳接触方向、裸饼的弯折、果实成熟度和包装局部折痕。只提供整件默认接触区域的情景，未逐区测量。

### 12 月 29 日透明瓶与石榴

按拧紧瓶盖、夹持瓶身中段估计。假设随水量增加，可压缩的气腔缩小，留下永久折痕所需的载荷上升。液面、棱线和夹点会改变局部支撑，因此相邻两档保留重叠。此调整只修改损伤判据，不模拟瓶壁刚度或水流。

| 装量 | 净水质量 g | 旧区间 N | 新区间 N | 对数均匀抽样中位数 N |
|---|---:|---:|---:|---:|
| 空瓶 | 0 | 12–35 | 8–20 | 12.65 |
| 半瓶 | 278.53 | 15–40 | 15–35 | 22.91 |
| 满瓶 | 443.33 | 18–45 | 25–55 | 37.08 |

石榴采用 Squash 原尺寸，围绕包围盒长轴转动 −90° 放置。沿短轴的三个截面夹宽为 78.50、79.57、76.97 mm。仅在力学表面合并 0.4 mm 内的邻近顶点，修补果萼附近的细小孔道，保持原纹理和外观网格。损伤情景按侧夹果身估为 15–55 N。[整果压缩研究](https://doi.org/10.1080/10942910903291920)显示贮藏条件会影响力学响应，平板试验的载荷没有直接用于指腹阈值。

### 12 月 27 日复核

12 月 27 日第二轮逐项核对 95 件力区间。下表比较上一版（`857f745`）与当日版本。其余 91 件数值不变，含已确认的草莓、苹果、香蕉、猕猴桃和纸杯。未新增破坏试验。

| 物体 | 旧区间 → 现区间 N | 抽样中位数变化 N | 判据及参考条件 |
|---|---|---|---|
| 网球 | 40–100 → **100–300** | 63.25 → 173.21 | [ITF 形变测试](https://www.itftennis.com/media/15648/2026-technical-booklet.pdf#page=14)在总载荷约 95.64 N 下测形变。[准静态压缩曲线图 6.2](https://etheses.whiterose.ac.uk/id/eprint/14607/1/576971.pdf#page=105)给出更深压缩时的量级。按完好充气球开裂或卸载后明显永久变形估计。模型直径 60 mm，平板试样与指夹条件有差异。 |
| 大饼干、小饼干 | 0.5–12 → **2–12** | 2.45 → 4.90 | 默认夹完整饼身。[同类三点弯曲试验](https://documents.thermofisher.com/TFS-Assets/MSD/Application-Notes/crunchiness-biscuits-texture-analysis-rheometer-en-v293.pdf#page=4)两种样品约 5.95、7.24 N。原范围在对数均匀抽样时约 44% 低于 2 N。0.5 N 保留作预裂或悬空边缘的备选情景，未单独开启。两段[有支撑的摩擦记录](damage-review-1227.md#如何复核滑动记录)均缺断裂标签。 |
| 芒果 | 8–20 → **8–30** | 12.65 → 15.49 | [不同方向的重复受压试验，表 4](https://www.aeeisp.com/zgnjhxb/cn/article/pdf/preview/10.13733/j.jcam.issn.2095-5553.2023.09.016.pdf#page=4)在 30 N 反复加载 10 次后观察到局部损伤。保留软熟果低端，扩展较硬果身的上端。未测得本件一次夹持的起伤点。 |

[抓取程序](../../risk_mvp/frontend/harness.py#L102)取单指阈值时，若按资产上下限对数均匀抽样，基础阈值中位数为 `√(下限 × 上限)`。网页默认按算术中点排列，可切换到抽样中位数。两列都不代表实测均值。[分区模型](../../risk_mvp/appearance.py#L136)还可叠加局部系数。页面显示假设采用该区间时的结果，不改变训练物体、开关或抽样程序。

灯泡按灯罩开裂或接缝永久分离判定，照片无法确认是薄玻璃。饼干纸盒滑动时部分法向力估值超过原上限，但缺少卸载后折痕记录。空蛋糕纸托仅观察到折弯后回弹，原区间保留作折弯参考。薯片有可见断裂，仍不足以确定单指破坏力。

### 如何筛选尺寸

- 保留源模型的米制尺寸。项目的标准捏取模板对应 45 mm 方块。用 XHand 右手 URDF 和捏取模板计算拇指、食指末节碰撞网格在闭合方向的投影间距，张开约 123.9 mm，闭合约 31.9 mm。这两个数只描述两个姿态的投影。
- 本批采用保守筛选，主体至少 35 mm 厚，最长边不超过约 150 mm（网格容差 1 mm），质量 25–350 g。每件至少两条局部宽度在 38–82 mm，且与上述投影端点相隔 5 mm 以上。界限是筛选假设。
- SimSure 取原始 Robotiq 2F-85 整物抓取记录中的宽度。其他物体取放置姿态下 40%、50%、60% 高度截面沿 Y 方向的宽度。代表值为通过筛选的宽度中位数，所有原始值见清单 screen。鲁班锁须夹相交的木条，卷尺须避开尺带。外形尺寸与局部宽度可以差很多。
- 尚未进行 XHand 动态抓取。间距不能验证进手路径、稳定支撑、摩擦与碰撞。图册中与物体并排的手为零角度，标尺为 50 mm。

### 参数依据

**SimSure**　从 [SimSure-100K](https://huggingface.co/datasets/3dailab/SimSure-100K/tree/9a2b7fd82e05dea1db0a3d234f93b76cef29319e) 读取部件、质量、惯量和原始夹爪记录，按配准矩阵恢复 [Objaverse](https://huggingface.co/datasets/allenai/objaverse) 外观。锁定在零位，按平行轴定理合成惯量。修正卷尺上下朝向，同步旋转所有几何、惯量、质心及抓取位姿。保留原凸碰撞部件，按并集体积换算的密度只适用于此代理，部分物体空心或仅建了壳。重建刚体应优先使用显式质量和惯量。部分源碰撞体有加厚，九件的包围盒边界与可视模型最大相差约 3.5 mm。

九件的源 interaction_profile 都将 μ 标为默认值 1.0。保留原值及源抓取记录，使用以下可追溯的接触先验。换用这些参数后不继承源夹爪的成功结论。

- 卷尺、卷笔器、闹钟、撒盐瓶、杯装酸奶、电脑摄像头及魔方按塑料主体，用[鼠标、固体胶、订书机、充电器和肥皂盒](../phone_1225/parameters.csv)五组可重复食指滑动数据的中位数。金属相机和糖果铁盒采用[金属文具盒](../52/simulation/new_22.json)，木质鲁班锁采用[木块](../52/simulation/new_19.json)。糖果盒按原模型的金属部件类比，源自动材质标签为塑料。酸奶杯按封装刚体近似，未模拟杯壁压瘪和液体晃动。实际接触到胶面、皮套或金属盖时会有偏差。
- [YCB](https://ycb-benchmarks.s3.amazonaws.com/index.html) 提供纹理和网格。魔方质量参考[同尺寸商品净重](https://cuboss.com/shop/rubiks-cube-original/)。
- 五件果蔬取 [Squash 的扫描、仿真网格及类统计](https://cave.cs.columbia.edu/repository/Squash/downloads)。[原表](../../docs/squash_class_properties_v1.csv) 的 E_kPa 乘 1000 写入 Pa，mu_amontons 来自[与 GelSight Mini 指垫接触时的临界滑移](https://cave.cs.columbia.edu/repository/Squash/acquisition)，只作 XHand 接触先验。质量按类表观密度乘所选封闭网格体积计算。每类的质量和 E 分位区间见 identification。
- ν 作为材料假设。土豆采用[切割模型表 I](https://faculty.sites.iastate.edu/jia/files/inline-files/IROS19.pdf#page=5) 的 0.45。石榴、芒果、柿子和火龙果按果肉类比，取 [Hass 压缩研究](https://doi.org/10.1080/15538362.2020.1835602) 表 4 中 UF 组的初始值 0.33。未做逐件泊松比测量。

所有 μ 都是单一等效接触值。没有独立测定桌面摩擦或动静摩擦之差。沿用仓库 FEM 耦合换算方式，物体 friction_mu 设为 μ²/0.8，手端为 0.8。

## 复现与使用

需要从源数据重新生成新增 15 件时用第一行，首次需联网，源文件经 SHA-256 校验。若已有原 85 件资产、蛋挞模具及本地快照，第二行会重新生成新增物体并打包全部物体。仅准备训练时使用上面的 `restore.py` 即可。

```bash
.venv/bin/python dataset_release/100/build.py --new-only
.venv/bin/python dataset_release/100/build.py --zip
```

仅处理一件时在 `build.py` 后加 ID，例如 `ss_tape_measure`。已有全部资产时，用 `--index-only --zip` 重新打包。默认并发 3，可用 `--jobs 1` 降低内存。环境在 Python 3.12、NumPy 2.3.5、SciPy 1.18.1、Pillow 11.3.0、trimesh 4.12.2、MuJoCo 3.10.0、DracoPy 2.2.0、manifold3d 4.0.0、CoACD 1.0.11、TetGen 0.8.2、PyMeshLab 2025.7.post1 下验证。另用仓库图像处理依赖及 Noto CJK 字体。

- 本地解压 `outputs/dataset_101.zip` 后从 `dataset_release/100/index.html` 浏览全部物体，或从同目录 `interactive.html` 旋转新增物体。压缩包保留相对路径，重新生成需要本项目代码。
- [清单](manifest.json) 和 [CSV](simulation_all.csv) 中的资产路径相对仓库或解压根目录。每件新增物体单独放在 `dataset_release/100/assets/<id>/`。配置内 geometry 路径相对所在 JSON。长度用米，质量用千克，CSV 表头另注单位。
- visual.glb 为 Y 向上，visual.obj 为 Z 向上，后者使用合并贴图。离线三维预览从原 GLB 继承双面显示要求，避免卷笔器等薄壁物体的背面消失。surface.obj 为仿真表面，SimSure 刚体由多个封闭凸体构成，应按 hulls.npz 分部碰撞。rigid.xml 为可独立加载的 MuJoCo 刚体版本，包含纹理和显式惯量。软物体在此文件中也按刚体近似。
- genesis.json 提供项目的仿真设置。FEM 使用 fem.npz，字段为 vertices_m 和 tetrahedra。资产目录与训练分组独立，本次未改训练加载器。执行 `.venv/bin/python -m pytest -q dataset_release/100/test_catalog.py` 可核对清单、材料换算与本地模型。
