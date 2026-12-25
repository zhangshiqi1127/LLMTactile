# 单物体手机重建

在仓库根目录运行，原始照片和视频不会被修改。自动版采用传统视觉与数值优化，CPU 可运行，不下载模型权重。已有的苹果专用实验保留在下方。

```bash
./reconstruct --init item_001
# 放入照片和一段视频，按需编辑 phone_captures/item_001/object.json
./reconstruct item_001
```

也支持 `./reconstruct /完整/物体目录`、`./reconstruct ./相对目录`。给助手的指令可以写「重建 phone_captures/item_001，检查模型、贴图和逐视角对比」。初始化时 `name` 取文件夹名，`notes` 默认为「宽和高均为估计值。」。重复初始化保留原 JSON。无 JSON 时重建也会使用同样的默认值。每次创建新的 `outputs/phone_mesh/<目录名>_vN/`，也可用 `--out` 指定尚不存在的目录。

## 批量处理与复查

```bash
./reconstruct --batch --jobs 4 Coffee_Box Cookie Mini_bread Sponge
./reconstruct --batch --collect outputs/phone_mesh/Cookie_v3 outputs/phone_mesh/Sponge_v3
```

第一条命令为每件物体调用同一入口，默认并发 3 路，单件失败不打断其余任务。部分失败时总命令返回非零，查看批次目录里的编号日志。第二条命令仅汇总已有的完整输出。每次创建新的 `outputs/phone_mesh/batch_vN/`，打开 `index.html` 进入各模型和逐视角对比。`summary.json` 是机器可读记录，`assets.zip` 含全批模型、预览、备注和质量记录。单件 ZIP 另含离线网页。移动汇总网页时要保留与各版本目录的相对路径。

## 绕拍中断时的自动轮廓拟合

仍用 `./reconstruct 物体目录`。当默认配准和轮廓交集失败、没有人工提示且 `object.json` 填了正数 `width_mm` 和 `height_mm` 时，程序自动尝试 `outline`。当前支持两种外形。可以直接运行 `./reconstruct 物体目录 --geometry outline` 跳过前面的尝试。

- 薄片需要近椭圆的面、明显的弯曲和多个角度。拍清正反面，补拍接近桌面高度的侧面。高度填包含弯曲的总高。程序比较五种弯曲轮廓，用局部特征排除与正面重复的背面候选。缺少特征时，背面仍可能选错。局部厚度按先验估计。
- 锥形薄壁容器要求圆形端面、可区分的内外颜色和可辨别的径向折纹。请分别拍清开口、底面、侧壁。自动估计开口、底径和折纹数。壁厚和侧视图间的圆周转角仍靠近似。
- 与人工提示模式相同，宽、深、高约束的是局部三轴包围盒。未填深度时，薄片用近正面投影的长短边比例估计，圆口容器用宽度代替。测量值不等于重建精度。
- 程序仅在输出目录写入候选 `reconstruction.json`，其中 `auto_generated` 为真。输入目录无需新增文件。查看 `selection.json` 中的各次失败原因和所选模型，`work/training_iou.json` 记录训练轮廓复核结果。每组视频用首帧估粗轮廓，再分别细化三帧。中间帧只作邻帧检查。轮廓或视角证据不够时会停止。
- 默认将内外壁、杯沿两侧、底部和薄片正反面分开投影与补色。用 `--geometry outline --texture-mode surface` 单独检查无分层的通用贴图。结果和局限见[两件实测记录](../../docs/phone_mesh_outline.md)。

## 可选的人工辅助拟合

自动配准失效时，助手可按素材补充 `reconstruction.json`，与原始 `object.json` 分开存放。已有提示时默认命令自动使用；替换画面后请更新标注。文件中的 `media_sha256` 按视频、文件名排序的照片依次记录，防止标注错配。可用 `--geometry radial`、`sweep` 或 `hull` 单独检查原路径。新物体不会自动继承其他物体的提示。

- `sections` 沿 Z 轴或 `axis: "x"` 给出相邻截面。圆形用 [轴位置, 半径比例]，圆角矩形用 [轴位置, 横向比例, 纵向比例, 圆角比例]。轴位置通常从 −1 到 1，允许盖缘局部折返。圆角比例相对于短半轴。也可改用 `parts`，每项为 [中心三元组, 半轴三元组, 指数, 融合宽度]，在单位坐标内平滑合并超椭球。
- 该模式使用物体本地 X、Y、Z 三轴包围盒的宽、深、高约束。缺测轴可在 `size_mm` 中填 `width`、`depth`、`height` 的估值。不会改写测量文件。水平最大投影距离单独记录在 `max_horizontal_width_mm`。
- `views` 中每项用 `photo`（照片文件名排序，从 1 计）或 `frame`（视频从 0 计，选不重叠的偶数起始三帧）。`pose` 为 [方位角, 仰角, 顺时针滚转角]，单位度，正面为 −Y，右侧为 +X。把画面等比缩到长边 300，按左上原点标 `outline`，格式为平铺的多边形坐标或椭圆外接框两角。`band` 控制 GrabCut 搜索带宽，`weight` 为贴图权重，0 表示只用于几何。可选 `landmarks` 每行为 [归一化 x,y,z, 图像 u,v]，三维坐标按半轴归一化。
- `flex` 控制形变自由度，默认 1。三维控制点带平滑约束，回退自交步骤，按训练轮廓误差选轮次。先用照片投影匹配视频训练帧的 SIFT 细节，双侧训练帧都通过一致性检查才调整相机。每组三帧共用起始粗轮廓，逐帧细化，中间帧仅作邻帧检查。使用同一套相机比较初始与拟合模型。可在 `work/trace.json` 查看训练误差、所选轮次和相机校正。
- `mirror` 表示允许对缺观测表面做颜色镜像的轴列表，例如 [0] 表示 X 轴。经典模式只影响空缺，表面模式也影响弱观测区域。默认使用三维邻域补色。`uniform_light` 可用于表面颜色较均一的物体。贴图保留实拍光照，投影分数不能当作几何真值。按检查结果调过流程的素材属于开发集。

示例可查看本批各物体目录的 `reconstruction.json`。同样的提示也随单件和批量资产归档。

### 包装、折纸和多种材质

这些选项都写在单件 `reconstruction.json`。提示只绑定当前素材，代码不按物体名分支。

- 印刷盒子可在 `appearance.faces` 中按外法线指定面板，如 `{"+z":{"view":"p1","corners":[[70,35],[173,35],[195,261],[48,261]]}}`。按图片长边 300 标出左上、右上、右下、左下。只允许已登记的贴图训练视角。正负 Z 面在图中向右均为 +Y，向下分别为 +X 和 −X。四个侧面向下均为 −Z，按从外向内观察的左右顺序标注。应只用于近似平面。
- 杯壁、锥台等凸轮廓可用 `views[].rims` 替代 `outline`。每行依次是椭圆中心 x、y、两轴半径和顺时针角度，至少两行，取投影凸包。透明物体可以设 `band` 为 0 禁用颜色分割。这时邻帧共用标注，分数仅表示与提示一致的程度。
- 透明材质示例为 `"appearance":{"tint_rgb":[145,165,183],"opacity":0.2,"roughness":0.23}`。纯色替代背景投影，不能同时使用照片面板。GLB 使用透明混合，OBJ 的 MTL 写入不透明度。网页叠加远近两层可见面，不模拟真实折射。静态对比图显示实体。壁厚、透明度和粗糙度需在备注中标明依据。
- 周期折边用 `"template":{"family":"pleated","rings":[[0,21],[30,27,20,0.6,0,0],[55,30,4,2,10,35],[52,22]]}`。每行是高度、半径，可再附加周期数、径向振幅、高度振幅、相位角度。内壁按相反方向走，避免折回处自交。导出尺寸仍以三轴约束为准。
- `appearance.zones` 在多视角投影与补色前分开相邻材质。每项三选一，`rings` 为周期截面编号区间，`parts` 为组合曲面的部件编号列表，`box` 为按包围盒半轴归一化的最小和最大坐标。编号从 0 起，区间含左不含右，重叠处以后项为准。可加 `brightness` 限制 RGB 均值，例如 `{"rings":[10,14],"brightness":[170,255]}` 排除白边上的深色误投。分区与镜像、薄片和内外壁模式互斥。不能从无观测的分区恢复真实纹理。

### 空心器皿、把手和泵头

- `template.family` 设为 `profile`。用 `template.profiles` 中每项的 `points` 描出一圈闭合截面，依次给出 [半径, 高度]，从外壁沿口沿折回内壁。实心端面首尾点落在轴线上。可用 `aspect` 设置椭圆截面的深宽比，范围 (0, 1]。
- `template.extrusions` 中每项用同单位的 `points` 和 `half_width` 定义挤出件。可设置倒圆半径 `round`、绕 Z 轴从 +X 向 +Y 的角度 `azimuth`（度）和等角重复数 `count`。各部件应与主体相交。
- 在顶层以 `expected_handles` 声明通孔数，默认 0。普通敞口杯不计杯口，有一只环形杯把填 1。可在各视角的 `holes` 中列出能看到背景的内轮廓，每项与 `outline` 使用同一套平铺坐标。拟合和导出均校验孔数、单一封闭体和自交。
- 缺少某轴实测值时，顶层 `aspect_xyz` 可代替 `size_mm`。按宽、深、高顺序用首个已测轴定标，仅推算空缺轴。三轴都没测时，数组按毫米占位，不能当成实测值。
- 表面补色模式下，`appearance.end_faces` 可将指定训练照片限制在顶面（1）或底面（−1），如 `{"p3": -1}`。使用时关闭镜像。仅对无印花的内壁，可用 `appearance.plain_inner_axis` 给出相对包围盒中心的 [x, y] 轴心，两轴分别按半宽、半深归一化，按高度从实拍内壁取中位色抑制倒影。

### 对照贴图流程

同一素材可用三种方式运行。辅助拟合有 `appearance` 字段或使用自动轮廓拟合时，默认启用表面补色。径向模式发现空白时，默认从三维邻域平滑延伸颜色，避免拉长边界像素。用 `--texture-mode classic` 恢复旧方法。扫掠和轮廓交集沿用原路径。每次都新建结果目录，参数覆盖仅写进该次输出的配置副本。

```bash
./reconstruct chip_tube
./reconstruct chip_tube --texture-mode classic
./reconstruct chip_tube --texture-mode surface
```

- `classic` 复现旧版投影和邻近补色。`surface` 单独测试按照深度可见性、掠射角、分割边距加权，再按三维距离多尺度插值的效果。该方法会在没有直接观测的位置损失纹理，薄壁和邻近的不同材质也可能串色。两种对照都关闭专用区域参数。批量入口支持同名参数。
- 默认 `auto` 加载已有提示。`"appearance": {}` 等同于通用表面模式。可按训练视角 ID 配置 `weights`、`trim` 和 `min_chroma`，分别控制相对权重、轮廓排除带倍数和低饱和区的软抑制。只对明确的彩色单一材质使用饱和度过滤。允许镜像时可用 `symmetry_sources` 限制来源。补出的区域只作外观参考。
- 仅圆截面支持 `bands` 和 `wrap`。前者按高度分段，对同一圈的颜色取稳健中值，保留可调比例的实拍细节。`wrap` 按数组顺序叠加实拍面板，`longitude` 为展开后的起止角，0° 对应 −Y，90° 对应 +X，`height` 是建模截面坐标。用 `source_angles`、`source_height` 定义相机相对角及源高度，或用 `curves` 标注图片内的上下边界并指定 `image_size`。未配准的额外偶数训练帧必须登记在 `extra` 并提供边界线。示例见漱口水和薯片筒目录。这些分区需要人工检查。
- 新版 `coverage.json` 中的 `unobserved_body_uv_fraction` 是镜像、插值和面板覆盖之前的直接观测空缺率。旧版仍用原字段，曝光、置信度阈值和区域划分不同，不能直接把两版空缺率当成精度比较。

### 局部纹理与材质

下列选项按需写进 `reconstruction.json` 的 `appearance`，仅在辅助拟合时使用。新物体需要按照片选择区域，不会自动识别绒毛、叶片或标签。坐标以 `work/rgb` 中的图为准。只取训练视角，标注要和原素材一起保留。

- 同色织物用 `swatches`。例如 `[{"zones":[1],"view":"p1","rect":[240,340,120,90],"frequency":640,"contrast":5}]`。分区编号从 1 起。矩形依次给出左、上、宽、高，选无图案、无阴影的区域。提取毛纹并沿三个坐标平面投影，频率单位为每个拟合长度对应的采样像素数。两种织物相接时可用 `soft_join` 指向按部件划分的分区。独特的刺绣需另用局部投影保留。
- `patches` 用一张清晰照片定位图案。例如 `[{"view":"p1","axis":"z","bounds":[0.5,0.77],"rect":[544,677,219,480],"feather":43,"match":0.9}]`。沿指定轴以包围盒半轴归一化，两个阈值决定过渡和朝向。端面可用 `chroma:[1,0]` 选取绿色相对红色突出的区域，排除其他视图中的重复投影。配合 `center:[u,v]` 和 `polar:[每弧度像素数,最远采样半径]` 避免边缘拖长。
- 包装印刷可将 `wrap` 每片的 `curves` 换成 `rails`，例如 `[[0,[[10,5],[70,5]]],[0.4,[[8,30],[72,32]]],[1,[[12,95],[68,94]]]]`。沿高度从顶到底列出比例和等角度控制点，配合 `image_size` 使用。`normalize_wrap:true` 对重叠区域的羽化权重归一化。`ink_rgb` 只在色相相近的高饱和区域压缩色差。`discs` 用端面照片的 `center`、`axes` 和归一化 `radius` 指定采样范围，`sign` 选端，`rim`、`end` 和 `metal` 由端面向内数截面并定义卷边颜色。
- 固定轮廓曲线的直立圆罐可用 `align_panels:true`。先展开印刷，再用每个片段前后训练帧的轮廓、局部对比度和色度优化相机。仅在两帧纹理相关性各提升超过 0.02、轮廓 IoU 各下降不超过 0.012、偏角修正相差不超过 6° 时采纳。中间帧由两侧相机插值，诊断见 `work/panel_alignment.json`。这些是经验阈值，相邻帧不能代表独立采集。
- `relief` 在 0 到 2 之间，按照片明暗推算法线贴图。`metallic` 在 0 到 1 之间。两者是外观近似，不改变碰撞网格。GLB 内嵌材质，OBJ 的法线图另存为 `normal.png`，不同查看器对 `norm` 指令的支持有差异。

### 同角度对比

用脚本生成同角度的离线对比。按需重复 `--item 旧目录 新目录 方位角 仰角`。输入需要包含 work，脚本会核对素材、几何、UV、相机和检查轮廓。默认要求几何和相机完全相同。显式加 `--revisions` 可比较重新标定的版本，仍要求同一素材、同一组检查轮廓和相同尺寸，并在网页注明变化。可选的 `--diagnose-yaw` 另用圆筒的前后训练帧估计绕轴偏差，结果仅供排查，不改变相机、交付模型和原始分数。对比页内嵌两版 GLB 和实拍裁图，分享前请检查内容。

```bash
D=outputs/phone_mesh
.venv/bin/python scripts/phone_mesh/texture_review.py --out "$D/my_review" --diagnose-yaw \
  --item "$D/Mini_bread_v3" "$D/Mini_bread_v4" 90 0 \
  --item "$D/chip_tube_v3" "$D/chip_tube_v5" 51 7
```

本轮结果与适用边界见 [贴图复查记录](../../docs/phone_mesh_textures.md)。

## 采集与定标

- [输入目录说明](../../phone_captures/README.md) · [空模板](../../phone_captures/object.template.json) · [测试记录](../../docs/phone_mesh_pipeline.md)
- 输入至少一张照片及一个视频，优先 JPEG、PNG 和 MP4。也会识别 WebP、BMP、TIFF、MOV、M4V、AVI、MKV，能否读取取决于本机 OpenCV 编解码器。推荐不同方向的清晰照片，覆盖顶、底和侧面，避免只拍重复角度。
- 适合颜色或亮度与背景有差异、形状稳定、能看到表面细节的单物体。请从顶部开始，保持主体完整入镜。亮度变化、遮挡、相似颜色背景、强反光和摄像头切换会增加误差。径向模式首段按正面朝上处理，第二长段达到长度阈值时默认发生过翻面。录制过程中没有翻面但跟踪中断时请加 `--single-pass`。
- 径向、扫掠和轮廓交集模式下，`width_mm` 是水平投影最远两点间距，`height_mm` 是轴向高度，`depth_mm` 是水平方向垂直于最大宽的跨度。填正数或 null。依次优先选择宽、高、深中的第一项等比定标，其他项用于算偏差。不会沿三个轴独立拉伸。若都没填，标注 `unscaled` 并暂设宽 100 mm。补测后更新 JSON 再运行即可。
- `mass_g` 仅记录质量。可在 `notes` 里写任意合法 JSON，也可新增字段，随成品复制。自定义字段不会改变拟合。ZIP 含填写的备注及局部拍摄画面，分享前请检查。
- 新环境使用 Python 3.12 及本目录 requirements.txt。可用 `uv venv --python 3.12 .venv-phone`、`uv pip install --python .venv-phone/bin/python -r scripts/phone_mesh/requirements.txt`，然后设置 `export PHONE_MESH_PYTHON="$PWD/.venv-phone/bin/python"`。当前工作区有现成环境，根目录命令会加载本地依赖。指定解释器请用完整路径。

## 自动选择几何

默认 `--geometry auto`。存在辅助提示时优先按提示拟合。无提示时首选模式只看照片轮廓。备用的独立轮廓拟合还使用宽高比、视频和外观证据。所有自动选择均不使用物体名、文件夹名或备注。下表是工程启发式，结果记入 `selection.json` 和 `quality.json`。可用 `./reconstruct item_001 --geometry sweep` 等命令手动选择。

| 模式 | 适用情况 | 方法及限制 |
|---|---|---|
| `radial` | 紧凑、近似凸的单体 | 椭球初始化，优化径向样条。适合从中心向外只有一个交点的形状。 |
| `sweep` | 细长、可弯、有两个端点 | 由照片两侧轮廓估计中心线，按可见边界联合优化相机、三维中心线和椭圆截面。两端要完整入镜，至少一张照片显示主要弯曲方向。弯曲面视作水平面，厚度方向为高。对称、扭转和侧面缺失会造成歧义。 |
| `hull` | 通孔、多个明显凹口或其他复杂轮廓 | CPU SfM 求位姿，用多视角轮廓交集和稀疏点的局部平面逐级雕刻体素，验证网格再展开 UV。只取最大连通相机组，首个有效视频视角近似向上，扁平物体可微调主轴。需要清晰纹理、稳定前景、充分重叠和可见孔洞。深盲孔和透明表面不可靠。 |
| `outline` | 相机轨迹断开且原始轮廓能支持薄片或薄壁形状 | 按宽高比筛选模型族，估计各视角初始姿态，优化受尺寸约束的网格。薄壁内腔和厚度依赖先验。 |

检查前 12 张照片。至少两张出现显著孔洞或多个深凹口时优先选 `hull`，仅一张照片时按该张判断。否则，最大跨度平方除以轮廓面积的中位数达到 2.55 选 `sweep`，其余选 `radial`。全自动时如前两类参数曲面配准或拟合失败，保留失败记录并尝试 `hull`。若 `hull` 仍失败且提供了宽和高，尝试 `outline`。显式 `--poses flow/sfm` 且几何为 auto 时沿用径向模式。只有径向模式使用 `--single-pass`。非径向模式不假设人工翻面时间。

### 椭圆形物体的自动处理

照片轮廓轴比的第 75 百分位达到 1.25 时，径向模式会检查视频的三轴估计。若长轴能可靠区分，首帧接近俯视，且不同段的轴长估计相符，`ellipsoid.py` 分别估计水平长短轴和高度。此判断不使用名称或实测尺寸。翻面默认绕长轴，若素材只拍了同一面，请用 `--single-pass`。

多段拍摄时，用多对分布较广的特征匹配接回原本遗漏的片段。对仍未配准的照片，按局部暗斑生成候选旋转，并检查投影轴比和局部对比度，至少三个不同视频帧支持才接纳。三轴模式将贴图的颜色和细节分开融合，减少高清照片与视频切换时的明暗跳变。查看 `quality.json` 中的 `triaxial`、`extra_tracks`、`recovered_photos` 和 `work/calibration.json` 中的配准证据。未观测 UV 比例为零也可能存在斜视或虚焦。

## 自动流程与检查

1. 径向模式的 `orbit.py` 从照片中央估计前景颜色或亮度，对视频目标轮廓归一化，做双向光流跟踪及旋转估计。用 SIFT 检查短时丢失，筛选清晰帧，匹配照片。文件名排序对应 p1、p2 等，v 后为从 0 开始的视频帧号，映射见 config.json。未配准照片只参与初始前景统计。
2. 径向模式的 `reconstruction.py` 在光流模式下由椭圆和轮廓近似相机与翻面角度。`--poses auto` 默认在至少 3 张照片配准且匹配内点中位数达到 45 时，尝试 `refinement.py` 的 CPU COLMAP 稀疏重建和束调整。它检查相机覆盖、跨段连接、重投影残差与点数，失败自动回到光流。`--poses flow` 跳过稀疏重建，无需 pycolmap。`--poses sfm` 强制尝试，失败会报告错误。阈值为工程启发式。
3. 径向模式初始模型采用拟合椭球。迭代版用轮廓支撑平面、可用的稀疏三维点和光滑约束，做 10 次鲁棒重加权样条拟合，按训练误差选择迭代轮次。没有苹果轮廓、特定颜色、果梗或物体类别的预设。默认 3072 × 1536 纹理（长条模式为 1536 × 3072），用深度、夹角、曝光和反光权重融合照片与 20 个以内的视频视角。快速预览可加 `--texture-width 1024`。
4. 留出视频帧不参加跟踪、贴图、形状或调姿，其相机由相邻采样帧插值。初始、优化两版共用相机和素材，分别烘焙。交付版与优化版一致。命令最后重新载入导出文件验证封闭性、自交、尺寸、UV、纹理及重投影，生成 ZIP。未使用外部模型代理反复调参，循环由脚本执行。
5. `viewer.html` 可离线切换模型、灰模和视角，展开留出对比、参与建模的照片对比以及分割概览。可单独看 `comparison.jpg`、`photos.jpg`（有照片配准时）和 `preview.jpg`。建议先看 `quality.json` 和 `work/masks.jpg`，再看 `work/trace.json`、`work/calibration.json`、`benchmark/metrics.json`、`coverage.json`、`asset/info.json`。
6. `asset/` 提供带 UV 贴图的 GLB 和 OBJ、MTL、PNG 以及无贴图的封闭 PLY。单位为米，GLB 为 Y 向上，OBJ 和 PLY 为 Z 向上。GLB 的 UV 接缝有重复顶点，几何校验会先合并。没有生成碰撞代理、接触参数或四面体。光流模式主要依赖外轮廓，内凹和细小凸起可能只保留贴图。径向表面无法可靠表达通孔、杯把、深空腔等结构，手机贴图也会保留光照。

```bash
.venv/bin/python scripts/phone_mesh/test_pipeline.py
.venv/bin/python scripts/phone_mesh/verify.py outputs/phone_mesh/orange_v2
.venv/bin/python scripts/phone_mesh/synthetic_check.py outputs/phone_mesh/new_block_test
.venv/bin/python scripts/phone_mesh/synthetic_check.py outputs/phone_mesh/new_ring_test --shape ring
```

合成测试需用新的输出路径。真实物体上的相邻帧得分只能用于诊断，泛化验证还需要独立采集和实测几何。

## 苹果专用流程（保留用于复现实验）

适用于有纹理、近似圆整、拍摄中形状稳定的单个物体。当前默认轮廓、颜色阈值、高光校正和果梗都针对这颗苹果。只使用传统视觉和数值优化，无模型权重，无需 GPU。

### 本地运行

在项目根目录执行。本次使用已有的 .venv，仅把缺少的 pycolmap 安装在 outputs/phone_mesh/deps。新环境可用 Python 3.12 单独安装本目录 requirements.txt。

```bash
export PYTHONPATH="$PWD/outputs/phone_mesh/deps${PYTHONPATH:+:$PYTHONPATH}"
job=outputs/phone_mesh/apple_v1
.venv/bin/python scripts/phone_mesh/verify.py "$job"
.venv/bin/python scripts/phone_mesh/run.py --inputs "$job/inputs" --out outputs/phone_mesh/apple_replay
```

重跑请用新输出目录。默认生成 3072 × 1536 贴图，快速检查时可加 --texture-width 768。inputs 里 p1.jpg 至 p7.jpg 按发图顺序对应，capture.mp4 为原视频。本机输入使用符号链接，移动原件后需要更新链接。视频帧号从 0 开始。work/hashes.json 记录输入摘要。

有实测轴向高度时，只需从原始拟合值等比重导出。下面的 65 是命令示例，结果保存在独立的 height_65mm 目录。

```bash
.venv/bin/python scripts/phone_mesh/run.py --out "$job" --rescale-height-mm 65
```

### 换物体与迭代

1. 复制 apple.json，用 --config 指向新配置。照片命名为 p 加数字，每组保持相同镜头和分辨率。frames 选清晰、互相重叠的绕拍帧，避开手和明显运动模糊。holdout 选独立照片和视频帧，做研究时优先额外拍一圈或整段留出。texture_views 只用训练视角。release_extra_photos 只在评测完成后加入。
2. 先看 work/masks.jpg。默认按红蓝通道差分割。其他颜色可在输入目录提供 masks/p1.png、masks/v0001.png 等原分辨率二值图，白色为物体。画面被截断时只使用可见边缘。轮廓错误时先改掩膜和帧列表。
3. top_tip 和 bottom_center 是同一顶部和底部特征在不同训练图中的像素坐标，左上为原点。各取至少两个有视差的视角，reference_view 选一张侧面训练照。当前支持一组连通重建，或两组能靠果皮特征配准的正反面重建。若出现多组、丢帧或配准失败，检查重叠和反光，补拍侧面到翻面之间的过渡视角。
4. 对无梗物体设置 stem 为 false。新类别需替换 shape.py 的 prior 轮廓并检查 texture.py 的红色曝光假设。模型为从中心沿各方向只有一个表面交点的径向曲面。杯把、空腔、香蕉等需要替换几何表示。轻量复用的部分是相机、可见性、评测和导出流程。
5. 用 comparison.jpg、灰模、work/trace.json、benchmark/metrics.json 和 verify.py 复查。迭代先检查掩膜、配准与可见性，再调曲面正则与曝光。看到轮廓好而纹理错位时，优先核对相机和翻面对齐。基于留出集调参后，应另设独立测试集。
6. 采集时固定镜头、曝光和白平衡，柔光下拍高低两圈，物体完整入镜。翻面后留足与原侧面的重叠。用卡尺记录长宽高或把已知尺度标记放在与物体刚性关联的位置。优先保留手机原片。

### 评测约定

- capture.py 和 registration.py 用掩膜内部的 SIFT 特征及 CPU 版 COLMAP 做运动恢复结构和束调整。两组时，先用近球面约束估旋转，再用跨组匹配射线优化相似变换。留出图像只对固定三维点做 PnP 估姿，不参与训练重建。
- shape.py 的直接版采用固定旋转轮廓，只估平移和整体尺度。优化版用周期三次 B 样条拟合径向距离，迭代 10 次，联合轮廓支撑平面、三维点、极点与平滑约束。轮廓不能单独恢复内凹。果梗尖位置由三角化给出，梗身和局部凹陷含先验。
- texture.py 用深度缓冲、观察角度、采样密度和高光权重融合投影。贴图含部分现场光照，果梗颜色为近似。coverage.json 只统计需要最近邻补洞的果身 UV 像素，不能据此判断每处都有高质量观测。
- evaluate.py 在相同相机投影下计算轮廓交并比、双向平均轮廓距离占观察掩膜等面积圆直径的百分比、共同前景内的带通灰度相关系数和原始 RGB 平均绝对误差。均值为每视角等权。光照、自动掩膜、相机估计和相邻帧都会影响分数。
- viewer.html 是模板。打开输出目录同名文件可离线切换三个 GLB。GLB 沿 +Y 向上，OBJ 和 PLY 沿 +Z 向上，单位米，原点在包围盒中心。带 UV 的 GLB 在接缝处复制顶点。几何检查用合并接缝的表面，单独使用几何时优先选 PLY。未生成物理参数、碰撞代理或 FEM 四面体。

### 组合结构、分区投影和称重变体

[12 月 25 日这批实物](../../dataset_release/phone_1225/README.md)附逐件可复用的几何和取样标注。仍使用 `./reconstruct 目录名`。参数随拍摄内容变化。以下选项均写入单件 `reconstruction.json`。

- 三轴按物体自身确定，可把长轴放在 X 方向。若有独立的正交比例估计 `aspect_xyz`，可启用 `check_width_height`。仅当原宽高比与比例估计相差至少两倍、对调后相差不超过 1.2 倍才交换，记录在 `info.json` 的 `axis_sources`，保留原测量文件。不确定时应检查照片。
- `template.family = loft` 的 `rows` 每行为轴位置、两个半径、超椭圆指数、两个偏心量、周期数、径向相对振幅、相位角度。按内壁回折可建立薄壁容器。见鼠标和月饼托。极小的固定种子扰动用于处理共面三角形，导出前仍做拓扑与自交检查。
- `template.family = assembly` 以 `span` 指定建模范围，`samples` 指定最长轴网格数。按 `solids` 顺序合并或用 `cut` 挖孔。每项给出中心、XYZ 欧拉角（度）、半轴与指数，或给 `outline` 二维多边形和挤出厚度。可加倒角、融合带、波纹、圆环。示例见夹子和充电器。用 `expected_handles` 检查孔数，`fixed_shape` 固定几何，仅拟合相机。
- `appearance.layers` 按顺序在物体坐标系内选择区域。包围盒半轴归一化到 ±1，可指定法向、椭球、羽化宽度和混合比例。照片用 `view` 和长边 300 坐标下的 `corners` 定义四边形。以 `axes` 指定面板横向和纵向，或用 `grain` 取重复纹理。颜色用 RGBA 四个 0–255 分量。支持 GLB 透明贴图和 OBJ 的 `map_d`。
- `align_panels` 也可用于 `faces` 平面包装。用照片绘制独立参考，分别匹配两侧训练帧。180° 旋转候选需满足纹理相关性大于 0.25 且提升超过 0.12，轮廓 IoU 下降小于 0.012。通过双帧复核才更新位姿。留出的相邻帧不参与优化。
- 直立瓶设置 `fixed_shape` 并在 `appearance.transparent_profile` 填空瓶质量 `tare_g`、归一化瓶盖起点 `cap_from`、有效体积比例 `interior_fraction`。默认液体密度 1000 kg/m³。用外廓逐高度截取积分，按净质量求静置液位，不手填 `level`。同一瓶型要共享尺寸、几何与空瓶质量。
- 若只有称重有变化，运行 `PYTHONPATH=outputs/phone_mesh/deps .venv/bin/python scripts/phone_mesh/variant.py outputs/phone_mesh/soapbox_v3 soapbox_empty 24.24`。另建版本并重新校验。带液面材质时必须重新重建。

### 真实空隙、卷边和局部起伏

- 浴花使用 `assembly` 的 `sleeve` 生成带开口的折片。每片在局部 XZ 平面内绕行，沿 Y 延展，`wall` 指定厚度。可用 `filter_voxels` 清理采样不足的细缝。`exterior_only` 填充封闭内腔，适用于没有封闭空腔的薄片集合。先在体素网格中融合，再检查化简前后的欧拉示性数和导出后的自交。`envelope` 以起始半径和过渡长度压缩外缘。纱线级小孔由 `appearance.weave` 的间距和线宽占比产生，仅在渲染时镂空。
- 折叠伞使用 `pleated_shell`。`path` 是沿长轴的轴位置、半径序列，向回走形成内壁。每行 `warp` 指定轴位置、褶皱强度、旋转角度、轴向偏移幅度、多边形权重。`core` 保护中轴，`drape` 在相邻层之间共用偏移、缩放和斜度。垃圾袋卷使用 `roll`，以圈数 `turns` 和层厚占螺距的比例 `fraction` 生成连续带。
- 湿巾使用 `compressed_seams`。`sections` 中每行给出轴位置、半宽、半高、偏心、褶皱权重和封边权重。用 `appearance.faces` 的单面 `span` 指定印刷区占面板两轴的比例。向日葵和草莓使用 `assembly` 的 `profile` 旋转截面及 `blade` 叶片，叶片参数依次是拱高、中脊高度和尖端收缩量。
- `sculpt` 在轮廓拟合后细分网格，支持 `stamps` 沟槽和凸起、`teeth` 齿边、`wrinkle` 包装折纹。`impression` 用训练照片的 +Z 校正面板近似浅浮雕，仅适合颜色较均一的压花，深浅受光照影响。各项处理均保持输入总尺寸，并且对两版网格使用相同细分。与依赖顶点编号的部件及展开贴图分开使用。
- `appearance.occlusion` 按多个方向的可见性估计折层和凹槽内的遮蔽，强度范围 0–1。局部投影可用 `basis` 定义斜向分区，用 `reject_gray` 抑制低色差背景。透明瓶的 `tint`、`absorption` 控制瓶壁颜色和装水区域的减色量，与称重和液位计算独立。

### 挂绳、卷绕与包装方向

- 在 `assembly` 的 `cords` 列表中，为每条绳或金属丝提供 `path` 三维控制点和 `radius`。两者与主体使用同一坐标系和单位。自然三次样条穿过这些点，需要与主体相交。半径至少 1.5 个体素，使用 `appearance.cord_rgb` 设置实心颜色。绳线依赖顶点属性，不能和 `sculpt` 的细分同时使用。可参考浴花、夹子的配置。
- `pleated_shell.winding` 依次为起点、终点和卷绕角（弧度）。起点一侧卷绕最强，靠近轴心或终点时逐渐减弱。`compressed_seams.crimp` 依次为压纹节距和幅度，需用偶数个采样点。用 `seal_bend` 单独缩放薄封边的弯曲。
- 叶片的 `veins` 用周期数与高度控制叶脉。`bow` 是部件中部沿局部 X、Y 的偏移。`ribs` 用节距和高度描述表面起伏。
- 局部照片图层同时给出 `axes` 和外法向 `normal` 时，按图像纵轴向下的约定检查投影方向。镜像默认水平修正，可用 `flip_axis: 1` 改为垂直修正，刻意复用反面时可用 `allow_reflection: true` 保留原方向。正反面图案相似的包装还需对照条码、日期、端面和图案位置确认相邻关系。
