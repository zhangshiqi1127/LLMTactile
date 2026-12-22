# 51 件物体的模型与参数

> 这是历史版本。[当前 52 件物体库](../52/README.md) 包含 27 件实物，保留原训练与测试划分。

当前清单包含 **19 件手机重建实物，32 件保留原资产**。对原 43 件物体替换 11 件、新增 8 件，总数及旧物体 ID 保持不变。厨房海绵、小面包、软捏捏玩具和豆腐按软体分类，其余 15 件手机实物按刚体分类。全表共 22 件可变形候选、29 件刚体候选。

[19 件实物交互参数](interaction_candidates.json) 和[复算说明](../../docs/phone19_parameters.md)单独提供。19 件可选包采用 17 件食指摩擦候选（含豆腐两组试用和单片薯片间歇接触试用）和 3 件软体按压拟合值。标准清单在 `xhand_contact_friction` 中标明采用的食指滑动候选，保留历史参考摩擦与原训练划分。

## 本次替换

| 原 ID | 实物和 GLB | 宽 × 深 × 高（mm） | 实测质量（g） |
|---|---|---|---:|
| teacup | [陶瓷马克杯](phone_mesh/Mug/Mug.glb) | 125 × 77 × 110 | 367.6 |
| new_21 | [洗护瓶](phone_mesh/Shampoo_bottle/Shampoo_bottle.glb) | 79 × 68 × 243 | 96.3 |
| new_15 | [冰淇淋脆筒](phone_mesh/icecream_cone/icecream_cone.glb) | 59 × 59 × 75 | 6 |
| new_31 | [豆腐块](phone_mesh/tofu/tofu.glb) | 69 × 35 × 23 | 66 |

杯宽含把，杯身直径约 77 mm，金属杯 `new_23` 保留。洗护瓶深度含泵嘴，由侧视图估计。脆筒按圆口估深。尺寸为约值。密度按质量除以重建体积计算，杯壁厚度和豆腐体积需复核。新实物的历史参考摩擦及损伤阈值沿用原 ID 的参考值，未做对应实物的接触标定。

[四件实物目录](phone_mesh) 包含带贴图的 GLB（Y 向上）、OBJ/MTL/PNG（Z 向上）、保留通孔与内腔的封闭表面 PLY 和 surface.obj（Z 向上）、称重记录及物理和 Genesis 配置。网格单位为米。只提交模型和配置，不含拍摄原片。

## 下载和验证

本次四件实物直接随仓库提供。Git LFS 的 v1 ZIP 是只读历史底包，只取该文件会缺少新版资产和清单。要分发当前完整版本，先获取底包，再合并生成可单独解压的 ZIP 和 SHA-256 文件。输出路径需尚未使用。

```bash
git lfs install
git lfs pull --include='dataset_release/51/*.zip'
python3 dataset_release/51/verify_package.py --export outputs/dataset_51_assets_parameters_phone19_v6.zip
(cd outputs && sha256sum -c dataset_51_assets_parameters_phone19_v6.sha256)
```

完整包内的 `docs/dataset_51_confirmed_v1.json` 与 [当前清单](manifest.json) 一致。旧候选详情保留在 `replaced_baseline.previous_record`，历史源包内的 15 件列表仅供追溯。新 checkout 可在仓库根目录执行以下命令，已有文件不会被覆盖。

```bash
unzip -n outputs/dataset_51_assets_parameters_phone19_v6.zip -d . -x README.md
python3 dataset_release/51/verify_package.py --extracted
```

校验程序检查底包、更新规则、51 个 ID 和引用路径，逐字节检查解压后的 19 件手机资产。旧快照内保留的历史文件不计为当前条目。

## 仿真加载

[原手机 15 件划分](../../docs/dataset_phone15_split.json) 仍为 12 训、3 测。新替换的 4 件未分组，可单独转换，不覆盖旧的训练和测试模型。

```bash
.venv/bin/python risk_mvp/frontend/phone15.py prepare --unsplit-only --no-settle --out outputs/risk_mvp/dataset51_phone19/prepare
```

在仿真进程调用 `risk_mvp.frontend.phone15.install(include_unsplit=True)` 可注册全部 19 件，新增 ID 为 `ph_mug`、`ph_shampoo_bottle`、`ph_icecream_cone`、`ph_tofu`。训练与测试集合不变。默认仍随机化摩擦。若要用选定摩擦，使用 `phone15.py eval --asset-friction -- run ...`，尚无候选的两件沿用参考。当前抓取流程的凸包碰撞会封住杯把孔和内腔。上述转换仅检查静态加载，不证明抓取或损伤表现。

## 参数和路径

- [manifest.json](manifest.json) 每个参数的 `value`、`kind`、`source`、`note` 标注数值、来源和局限。单位为 mm、g、kPa、kg/m³、N；使用 Genesis 时需按接口转换单位。
- [损伤范围](damage-ranking.md) 中单片薯片为 0.2–1 N，空蛋糕纸托为 0.4–1.5 N。启用损伤判定时从清单读取。两项按抓取反馈保守下调，尚未实测永久损伤力。[逐帧复核](phone_damage.json)给出对应帧和受力。其余项目沿用原值。
- 所有物体均有参考摩擦值，但这些值的接触对象不统一，**不能当作 XHand 对当前物体的实测摩擦**。手机资产质量来自来源包称重；`reference_friction` 来自历史参考值或先验，泊松比为先验，部分弹性模量为交互估计。
- 资产相对路径优先相对于 `risk_mvp/assets/dataset_44_snapshot_v1/` 解析，找不到时相对于仓库根目录解析。不同来源的材质和几何字段不可直接互换。

## 训练前状态

此包是 **51 个离线候选**，不是已接入训练的完整训练数据。没有已确认的 51 物体训练／测试划分；不要沿用旧 48 物体划分宣称新数据集已完成划分。部分手机重建软体仅通过基础检查；Genesis 场景导入、抓取、滑落和损伤表现仍需按实际训练配置核验。草莓、番茄和果冻等软体已有的网格或受力风险也应复查。当前训练入口仅按已有的手机 15 件划分读取清单。

数据资产来自 Squash、Objaverse/Sketchfab、PRL/YCB、ProjectSim、用户手机重建等。各资产按各自来源许可使用；清单提供来源，部分第三方素材的逐文件署名或再分发许可仍待核实，不应将整个压缩包当作单一许可的数据集。包中已知三个 OBJ 的 MTL 引用缺失，详见清单 `issues`；这可能影响外观加载。
