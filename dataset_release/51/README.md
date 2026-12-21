# 51 物体资产与参数：离线候选版本

本目录提供 51 物体清单、损伤力排序和 Git LFS 资产压缩包。15 件手机重建物体中，厨房海绵、小面包和软捏捏玩具按软体分类，另外 12 件按刚体分类。其余 36 件物体沿用原分类。完整清单共 22 件可变形候选和 29 件刚体候选。

Git LFS 中的 v1 压缩包保留原始采集配置和旧清单。当前分类见 [manifest.json](manifest.json) 和 [手机物体划分](../../docs/dataset_phone15_split.json)。校验程序对 v1 内嵌清单应用同一分类规则，再逐字段比对。需要单独分发新版时，在仓库根目录运行以下命令，输出到未使用的文件名。导出会更新两份清单和说明，并生成 SHA-256 文件。

```bash
python3 dataset_release/51/verify_package.py --export outputs/dataset_51_assets_parameters_phone15_v2.zip
```

## 下载和验证

先安装 Git LFS，在仓库根目录执行以下命令。解压时跳过包内的历史清单和说明。

```bash
git lfs install
git lfs pull --include='dataset_release/51/*.zip'
python3 dataset_release/51/verify_package.py
unzip -n dataset_release/51/dataset_51_assets_parameters_v1.zip -d . -x 'docs/dataset_51_*' 'risk_mvp/assets/phone_capture_dataset_v1/dataset_manifest.json'
cp -n docs/dataset_51_phone_reconstruction_v1.json risk_mvp/assets/phone_capture_dataset_v1/dataset_manifest.json
python3 dataset_release/51/verify_package.py --extracted
```

`unzip -n` 不会覆盖已存在的文件；如果本地已有同名资产，验证结果仅确认文件存在，不确认其与包内文件一致。建议从干净的 checkout 解压，并核对需要复现实验的资产哈希。解压会生成 `docs/`、`risk_mvp/assets/` 和少量 `outputs/phone_assets_v1/` 内容。包内的快照包含部分历史物体，不代表它们均属于当前数据集；以 `manifest.json` 的 51 条记录为准。

## 参数和路径

- [manifest.json](manifest.json) 每个参数的 `value`、`kind`、`source`、`note` 标注数值、来源和局限。单位为 mm、g、kPa、kg/m³、N；使用 Genesis 时需按接口转换单位。
- [damage-ranking.md](damage-ranking.md) 是用户审阅后的损伤力区间。区间是经验或跨来源候选，不是新物体逐个实测的损伤阈值；标记仍为 `enabled: false`。
- 所有物体均有参考摩擦值，但这些值的接触对象不统一，**不能当作 XHand 对当前物体的实测摩擦**。手机资产质量来自来源包称重；其摩擦和泊松比为先验，部分弹性模量为交互估计。
- 资产相对路径优先相对于 `risk_mvp/assets/dataset_44_snapshot_v1/` 解析，找不到时相对于仓库根目录解析。不同来源的材质和几何字段不可直接互换。

## 训练前状态

此包是 **51 个离线候选**，不是已接入训练的完整训练数据。没有已确认的 51 物体训练／测试划分；不要沿用旧 48 物体划分宣称新数据集已完成划分。部分手机重建软体仅通过基础检查；Genesis 场景导入、抓取、滑落和损伤表现仍需按实际训练配置核验。草莓、番茄和果冻等软体已有的网格或受力风险也应复查。当前训练代码不会自动读取此清单。

数据资产来自 Squash、Objaverse/Sketchfab、PRL/YCB、ProjectSim、用户手机重建等。各资产按各自来源许可使用；清单提供来源，部分第三方素材的逐文件署名或再分发许可仍待核实，不应将整个压缩包当作单一许可的数据集。包中已知三个 OBJ 的 MTL 引用缺失，详见清单 `issues`；这可能影响外观加载。
