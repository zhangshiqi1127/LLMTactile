# 用 AC 抓取桌面物体

启动前确保手上没有物体、五指不接触桌面或其他物体。每次真机连接后、首次运动前，脚本调用 XHand SDK 对五个指尖各清零一次（包括自动腕部扫描仅定位模式）。清零指令失败时停止，不在抓取中重复清零。闭合前仍检查已有载荷。

从仓库根目录运行。以下带 `--auto-wrist` 的命令都会移动真机，先将手和臂回位，指定资产时再经过 wrist_1 和 wrist_3，未指定资产时经过三个示教位置。开始前确保手中没有物体，路径无遮挡。定位使用腕部 D405 和已保存的手眼标定。

有苹果资产时优先参考[指定已有的三维资产](#指定已有的三维资产)。三种定位方式都将本次抓取输入保存为 obs.npz。

## 结果目录

每次执行 `scripts/grasp_ac` 使用独立的 `runs/<物品名>/<年月日_时分秒_短编号>/`。同一目录包含定位、规划与执行结果。先看 `result.json` 中的物品、模式、执行阶段和状态。completed 仅表示流程完成，是否抓稳需结合录像判断。复用已有观测时仅记录原路径，原目录保持不变。

新定位保留 `obs.npz`、`localization.json` 和各视角轮廓叠加图。无已知资产时还保留重建网格。原始 RGB-D、校正图、掩码和已知资产的变换网格仅作临时中间文件。新记录可直接复用抓取输入，无法重新做原始深度配准。

## 不使用资产时首次定位苹果

将一个苹果放在原海绵区域，三个视角都要能看见整个苹果。先采集并定位，暂不闭合抓取。

```bash
sudo -E ./scripts/grasp_ac --auto-wrist --object apple --locate-only
```

在打印出的本次目录中检查三个腕部叠加图。绿色是 SAM，紫色是重建轮廓。`localization.json` 记录世界坐标中心、轴对齐包围盒尺寸和各视角 IoU。`object_world.obj` 用于查看外形。抓取请用 `obs.npz`，它保留曲面，不会把轮廓垂直拉伸到桌面。

苹果未移动时，直接用本次实际路径启动抓取，运行后无需 GO 确认。

```bash
sudo -E ./scripts/grasp_ac runs/apple/实际时间_编号/obs.npz
```

## 每次重新定位并抓取

```bash
sudo -E ./scripts/grasp_ac --auto-wrist --object apple
sudo -E ./scripts/grasp_ac --auto-wrist --object generic
```

上面是两种可选命令，任选一条。除 `sponge` 外，名称仅用于标记数据。脚本利用高出桌面的深度区域生成 SAM 提示框，不进行物体类别识别。默认在世界坐标 (-0.42, -0.20) m 周围的 36 cm 见方区域搜索。若多个分离物体同时可见，可追加 `--target-xy -0.46 -0.20` 指定目标大致位置，按实际坐标替换。相互遮挡或紧贴的物品请先分开。

适合单个静止、不透明、接近凸形的桌面物体。重建以 2 mm 体素近似表面，凸包会填平凹槽。薄片、透明或反光物体、带把手的杯子和严重遮挡的场景不适合此方案。默认不估计重量。指定 `--risk` 可启用下文的易碎度评估和分力。

不传 `--object` 和 `--asset` 时使用黄色海绵 27 mm 模式。默认保存五指触觉和三路 RGB，追加 `--no-save-tactile` 关闭。Q、空格、Esc 或 Ctrl+C 中断后续命令，XHand 可能保持最后的目标位置。

## 操作与记录

- 单独回位用 `sudo -E ./scripts/home_arm_hand`。腕部较低时，回位过程先竖直抬高。回位结束仅确认 UR7e 到位，XHand 发送回位目标后不等待手指角度达标。
- 默认使用手动闭合。按 C 点动一步，按 Enter 结束闭合，确认抓稳后再按 Enter 抬起。使用 `--force-scale` 时按 AC 的逐指目标力乘以倍率，真机阈值最低 0.1 N，全部达标自动抬起。
- `--save-tactile` 默认开启，记录抓取阶段的触觉和正前方、左侧、手腕三路 RGB。保存到本次结果目录，包含 tactile.npz、mean.png 和 tactile.mp4。分析时直接使用带 `_N` 后缀的牛顿字段。旧版原始力字段需要除以 10。
- `--locate-only` 在生成 obs.npz 后结束。不要用已移动物体的旧观测启动抓取。

## 手动四视角

手动采集四视角（脚本只读关节位置，不发送运动指令）：

```bash
./scripts/grasp_ac --wrist --views 4 --object apple --locate-only
```

固定物体，请让整件物体在所有图中可见，不要只绕相机光轴转动。保留每次采集的 RGB、深度、内参、关节位置和手眼外参。不带资产的自动扫描默认使用三个示教点，四视角自动扫描需要先在 configs/v1/wrist_scan.json 的 joint_positions_rad 中加入实测 wrist_4（UR7e 六关节，弧度）。手动四视角的实测值在本次 raw/capture.json 的 samples.wrist_4.q。先确认各点间运动路径可用，手动采集不会自动覆盖示教配置。

## 指定已有的三维资产

使用 `--auto-wrist --asset` 时，默认回位后依次拍摄 `wrist_1` 和 `wrist_3`，直接从第一个示教点移动至第三个。脚本在世界坐标系中估计桌面高度，移除桌面和背景，用深度连通区域生成 `depth_masks/`，再用轮廓与深度配准已知 Mesh。无需 SAM，不做 RGB 纹理优化。配准结果交给 AC PoseCoder。抓取阶段的三路 RGB 录制不受扫描视角数量影响。

如需原来的三视角加 SAM，追加 `--views 3 --segmentation sam`。手动腕部和固定相机模式默认仍使用 SAM。目录 `asset_apple` 选用同名主体 `apple.obj`。也可以直接指定 OBJ、GLB、STL 或三角网格 PLY 文件。纯点云 `apple_surface.ply` 不适用。

```bash
sudo -E ./scripts/grasp_ac --auto-wrist --asset /home/amax/下载/asset_apple --locate-only
```

这条命令会移动机械臂采集两帧，但不会抓取。去掉 `--locate-only` 后会在配准通过时直接抓取。手动四视角可改用 `--wrist --views 4`。保留 `--object apple` 也可以，名称只用作数据标签。拍摄区域中应仅有一个目标，或通过 `--target-xy` 指定近似位置。

同目录 info.json 的 unit 支持 m、cm、mm。已知单位时锁定物理尺寸，只估计刚体位姿。没有单位说明时，GLB 默认按米，其余格式估计统一缩放比例。配准使用几何，不使用纹理。旋转近似对称的物体可能有多个相似解。localization.json 中 scale、rotation、translation 满足 world = scale × rotation @ vertex + translation，world 单位为米。

对于保留了 capture 和掩码的旧记录，也可以离线复用之前的数据，输出到新目录，不接触硬件：

```bash
.venv/bin/python -m risk_mvp.frontend.mesh_registration \
  runs/real_A/relocalized/apple_b9ac8a91ef2b \
  --asset /home/amax/下载/asset_apple \
  --out runs/real_A/asset_fit/apple_b9ac8a91ef2b
```

## Astra 视觉先验、CensorBayes 和三指分力

真机 `--risk` 默认通过启动用户的 Codex CLI 在线调用 Astra。发送去背景的接触点拼图、物体尺寸和质量，使用已登录账户的额度。模型分别估计整体和三个局部接触点的单指法向损伤起始力区间、等级和置信度。估计不能当作实测安全上限。网络失败、缺图或区间不完整时无法生成数值先验，不自动使用旧数值。已有同一定位、同一接触点的完整结果时可明确指定 `--astra-json 路径/astra.json`，不在线查询。新定位会保留 `contact_views.npz`，用于从保存的观测重新投影接触点。

可通过 `ASTRA_PROXY` 单独指定代理。未设置时优先使用本机已监听的 17891 端口，否则读取 HTTPS 代理环境变量。只统一推理子进程的代理变量。模型请求超时为 180 秒。请用 `--mass-kg` 提供实测质量。下面的命令会移动真机，示例苹果为 206 g。

```bash
sudo -E ./scripts/grasp_ac --auto-wrist --asset /home/amax/下载/asset_apple --risk --mass-kg 0.206 --save-tactile
```

AC 决定姿势，kin.check 在定位模型上预测拇指、食指和中指接触点。区域 0、1、2 按此顺序对应三处接触面。图中绿色数字表示投影与深度相符，橙色可能被遮挡。

- 整体和各指接触区域分别取对应区间的几何平均值为先验中位数。等级仅用于展示，不按等级查表或乘固定倍率。置信度调节先验宽度，提供历史时才使用删失观测更新。苹果沿用分力器输出，纸杯保留原有 0.1 N 执行目标。
- 使用训练网络需追加 `--censorbayes /实际路径/ensemble.pt --risk-group local`。只加载可信的 `risk_mvp/frontend/e2e.py train-cb` 完整 ensemble。普通 `train_risk.py` 导出的精简权重缺少相似度参考集。水果组用 local，其他组有 fragile、hard、deformable。抓前没有仿真稳定接触序列，这部分特征填零。报告会记录网络信任权重。
- 可选 `--slip-reserve 0.2` 为每个接触点预留 20% 的估计摩擦能力，取值范围为 [0, 1)，默认 0。只用于 `--risk`。规划约束为 ‖Ft‖ ≤ (1 − reserve) μ Fn，原有 μ/2 的软约束保持不变。增大裕量可能提高法向力和损伤风险，也可能使规划不可行。`allocation.json` 中的 `info.planned_friction_utilization` 按原始 μ 计算，是规划值，无法保证真机达到。纸杯仍使用独立的固定执行目标。
- 分力器把定位中心当作质心，按静态重力求解一次。默认摩擦系数 `--risk-mu 0.5`，默认把风险作为优化代价，不设损伤概率门槛。显式传入 `--risk-eps 0.05` 恢复 5% 预算。分力器留出 0.1 N 裕量，真机单指法向力仅要求非负，不另设目标上下限。触觉达标停指、关节行程与终端停止功能保留。预算是模型估计，不能保证实际损伤概率。求解不可行会在抓取前停止，自动扫描可能已经完成。
- 真机闭合和报告统一使用三轴合力。每指目标取分力器三维向量的模长，反馈取当前三轴向量减去闭合首帧三轴向量后的模长。风险模式自动抬升要求三指连续 10 帧均在各自区间内才抬起。Cupcake_Box 使用 ±0.5 N 容差且要求至少 0.1 N 接触，因此每指 0.1 至 0.6 N 均保持，超过 0.6 N 保持全手目标。苹果达到目标减 0.05 N 后保持该指，超过目标仍计为达标，不触发整手暂停。其他资产仍在目标下方 0 至 0.05 N 内保持。单指进入目标区间时保持该指关节目标，其他指继续慢速闭合。反馈跌出区间时该指恢复慢速闭合并重新计数。除苹果外，任一指超力时全手保持最后的关节目标，继续采样，不回退、不抬升。保持位置仍可能持续施力。超力后等待选择，即使读数恢复也不自动抬起。目视确认抓稳后按 L 抬升并放回（手动抬升不检查接触指数量或力阈值，未夹稳时可能掉落），Enter 原位松开，C 恢复判断，Q 中止。保持姿态可能持续挤压物体。达到 AC 原始目标角仍未达标时暂停并继续采样。按 C 重新检查，条件仍不满足则继续暂停。闭合反馈异常时退回张手目标并取消抬升。Enter 取消闭合并松开，Q 中断后续命令。抬起和保持阶段锁定手指关节目标，没有逐帧重新分力。`--risk` 与 `--force-scale`、`--locate-only` 互斥。

在本次结果目录保存区域等级图 `astra_regions.png` 和含分级信息的 `allocation.json`。完成松手后保存 `feedback.json`，记录合力目标和去皮后合力峰值和抬起确认方式。即使关闭五指视频也会写入这些摘要。不会根据抬起或掉落推断损伤。

同一实物、相同接触区域再次抓取时可追加 `--risk-history /实际路径/history.json`。只填已确认的法向力证据。以下仅示例，区域 0 在 1.2 N 时完好，区域 1 的损伤阈值落在 (0.6, 0.9] N。未知结果省略。不要直接将合力峰值作为法向力标签。

```json
[
  {"region": 0, "lower": 1.2, "broke": false},
  {"region": 1, "lower": 0.6, "upper": 0.9, "broke": true}
]
```

用已保存的定位文件离线规划，替换为实际路径。

```bash
.venv/bin/python -m risk_mvp.frontend.real_ac /实际路径/obs.npz --risk --mass-kg 0.206 --policy-only
```


## 每次抓取的视频与区域等级图

使用 `--risk` 时保存 `astra_regions.png`，即使后续分力不可行或关闭视频也会保留。图中 0、1、2 对应拇指、食指、中指，红色表示 fragile，黄色表示 normal，绿色表示 strong。空心圈表示投影深度不符或缺失。没有相机图像时使用正交投影。`astra.json` 保存每个区域的区间、置信度与理由，来源为 `astra_online` 或 `astra_json`。

开启 `--save-tactile` 后，定位和规划结束才开始录制，覆盖接近、闭合、抬起、放下和撤回。正前方和左侧使用固定 D435，第三路使用腕部 D405。三路启动失败会在执行抓取前报错。在本次结果目录保存以下文件。

| 文件 | 内容 |
|---|---|
| `scene_front.mp4`、`scene_left.mp4`、`wrist.mp4` | 640 × 480 彩色视频 |
| `tactile.mp4`、`mean.png`、`tactile.npz` | 五指触觉热力图视频、均值图、原始记录 |
| `rgb.json` 和三个与视频同名的 CSV | 设备序列号、帧数、错误、各帧对应的主机接收时间 |
| `astra_regions.png`、`allocation.json` | 开启 `--risk` 时的区域图、判断和分力报告 |

三路 RGB 按主机单调时钟匹配到最近的帧，与触觉视频共用 15 fps 时间轴。相机没有硬件同步。若录制中掉帧，视频会复用最近帧，可从 CSV 和 `rgb.json` 查看时间偏差。录制时暂存 MJPEG，退出机械臂连接后编码，成功后删除临时流。


### XHand 同帧诊断

默认随 `--save-tactile` 开启。每次观测临时包装本进程的手部读取方法，不增加 SDK 读取次数。断开后只在发现可疑数据时保存 `diagnostics.csv`，只含标记行，帧号从 0 开始。SDK 错误、板卡错误和回退标记按整帧显示，不能据此认定某一指故障。

- `sdk_error` 记录非零返回码，包括驱动忽略的错误。查看同一行的错误消息。
- `hand_fallback` 和 `composite_fallback` 分别表示手部驱动或组合驱动使用了备用观测。遇到这些标记应先排查读取失败。
- `calc_mismatch` 或 `raw_mismatch` 表示 SDK 与上层观测的三轴值不同。`trace_incomplete` 或 `missing_data` 表示诊断不完整。
- `force_drop_array_loaded` 用于筛查相邻两帧。上一帧合力至少 1 N，本帧低于前一帧的 30%，同时阵列各点模长之和仍至少为前一帧的 80% 且前一帧非零。该和仅用于判断连续性，不能当作合力。筛查不参与控制。

`tactile.npz` 新增 `sdk[帧, 指, 121, 3]`，第 0 项是合力向量，后 120 项是阵列，均为 SDK 原始数值。`observed_N` 是上层去皮前的模长。`read_ns` 为 SDK 返回时的单调时钟纳秒值，-1 表示未返回。`board` 的 12 行按 SDK 关节顺序排列，列名见 `board_fields`，缺失值为 -1。保留原有观测字段。

离线导出可用 `.venv/bin/python -m risk_mvp.frontend.xhand_diagnostics 路径/tactile.npz 路径/diagnostics.csv`。旧记录只能筛查上层观测，无法补回 SDK 错误码。

## 纯位置抓取

```bash
sudo -E ./scripts/grasp_ac --auto-wrist --asset /home/amax/下载/asset_apple --pose-only
```

该命令移动真机。AC 生成手腕和手指姿态，沿用 kin.check 对当前物体几何的首次指尖接触预测，自动插值到预测角度。没有力阈值、去皮、分力或受力补偿。真实接触可能早于或晚于预测。目视确认抓稳后按 Enter 抬升，未抓稳按 Q 中止后续指令，手指可能保持最后目标。默认仍记录触觉和视频，追加 `--no-save-tactile` 关闭记录。不要与 `--risk`、`--force-scale` 或 `--locate-only` 混用。

### 控制频率和力对比

`--risk` 和 `--force-scale` 的阈值闭合循环目标为 50 Hz。闭合时机械臂保持在下降终点，循环只下发手指目标，`--force-scale` 关节速度为 0.4 rad/s。`--risk` 闭合速度为 0.08 rad/s，到达几何预测接触姿态后或有非零反馈时降至 0.02 rad/s，最多闭合至 AC 原始目标角，没有固定闭合超时，等待期间仍会记录数据。终端打印闭合循环的实测平均频率。每周期扣除读写耗时，超时不补发动作。机械臂轨迹仍按 15 Hz 插值，视频为 15 FPS。记录时在机械臂运动的每三个周期分别安排 3、3、4 次观测，平均目标 50 Hz，间隔并非严格相等。可用 tactile.npz 的 time_s 和 read_ns 检查实际间隔。纯位置模式不使用触觉控制。

同时使用 `--risk --save-tactile` 时，触觉目录新增 `force_comparison.json`。planned_normal_N 是原分力器的法向目标，planned_norm_N 是分力器三维力向量的模长。measured_mean_norm_N 是各帧 SDK 三轴向量减去闭合首帧向量后取模，再按抬升、保持阶段分别求均值。`--force-scale` 保留 0.1 N 下限。`--risk` 对 Cupcake_Box 固定拇指、食指、中指各 0.1 N，其他资产直接采用预测合力，低于 0.1 N 时停止在规划阶段，自动定位可能已经移动手臂。阈值无法保证实际力不超调。原始规划值保留，实际闭合阈值 target_norm_N 在风险模式下保存在 allocation.json 的 info.target_norm_N 中。法向力仅用于分力器内部计算与报告对照。阶段缺失或数据非有限时相应均值为 null。分析时结合 diagnostics.csv 检查异常帧。
