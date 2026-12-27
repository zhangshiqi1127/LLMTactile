# 52 件物体的模型与仿真参数

**27 件手机重建，25 件保留原仿真资产。** 相对[上一版](../51/README.md)替换 7 件，新增喷雾瓶。保留原 15 件实物的 12 训、3 测划分，另外 12 件实物未分组。手机实物有 7 件软体候选，原训练与评估规则不变。

[逐件参数依据](evidence.html) · [52 件完整清单](manifest.json) · [27 件实物交互参数](interaction_candidates.json) · [本批参数 CSV](parameters.csv) · [损伤区间](damage-ranking.json)

2026-12-25 更换了草莓。当前外形为 40 × 32 × 33 mm，称重 21.75 g，食指滑动和损伤范围沿用上一颗。贴图修订对比页保留历史样品。

本地打开 [8 件实物交互页](index.html) 可旋转模型、看灰模与贴图、检查拟合及留出视角，并对照软体压入曲线。[贴图修订前后](textures.html) 对比毛绒玩具、草莓和饮料罐。[全部 52 件等比例图](../../docs_progress/index.html#dataset-52) 以 XHand 为参照。GitHub 文件页只展示源码，下载时请保留相邻目录。

## 12 月 27 日复核

网球改用 100–300 N 的永久损伤情景。旧区间 40–100 N 与常规弹性压缩载荷重叠。灯泡更新判据，饼干纸盒补充滑动记录的局限，均未改力值。详见[本轮复核](../100/README.md#本轮复核)。复现此前使用这套资产阈值的结果请保留旧版本（提交 `857f745`）。

## 五件物体的最终损伤区间

用户 2026-12-23 确定，由真机压坏记录换算，取代下文第三、四版中这五件的数值：草莓 2–10 N，苹果 12–25 N，香蕉 5–20 N，猕猴桃 5–20 N，纸杯 1–6 N。新的实验用 `--asset-damage` 读取。原 15 件基准不加开关时仍用历史范围，以便和旧结果对照。

## 第四版参数复核

[逐件依据](evidence.html)可筛选采用双方法估计的摩擦、来自同类压缩试验的泊松比及共旋模型未覆盖全段的物体。[总表](simulation.csv)保留原始组中位数、采用值、共旋复核载荷和误差。与第三版相比，11 件的仿真输入数值有变，另外 41 件沿用原值。没有改动质量、外形、训练划分与原基准默认行为。

| 物体 | 第三版 → 第四版 | 依据与限制 |
|---|---|---|
| 空冰淇淋脆筒 | 食指滑动 μ 0.870 → 0.933 | 10 组中 8 组有两种方法的有效读数，其中 5 组的压力中心间距不超过 3 mm |
| 粗蛋卷 | 食指滑动 μ 0.870 → 0.933 | 沿用脆筒的类比值，缺少本件记录 |
| 肉桂卷、编织面包、凯撒面包、芝麻面包圈 | ν 分别从 0.35、0.36、0.37、0.38 调至 0.235 | 同类面包小应变范围中点，保留原轴向 E |
| 桃子 | ν 0.48 → 0.290，E 55.22 → 65.72 kPa | 同类压缩参考及换算 |
| 李子 | ν 0.48 → 0.244，E 87.78 → 107.27 kPa | 同类压缩参考及换算 |
| 番茄 | ν 0.48 → 0.330，E 95.70 → 110.81 kPa | 整果表观应变比及换算 |
| 纸杯 | 损伤情景 1–6 → 1–8 N | 其他夹爪的纸杯压溃记录 |
| 猕猴桃 | 损伤情景 5–20 → 5–25 N | 同类压板试验中的果肉压伤 |

**滑动**　复核 133 组往返。25 件有选定的滑动估计。对每组取方向法和行程法在原时间、提前及延后 1 帧的中位数，再逐组取中位数。仅在两种方法共同覆盖至少 5 组且占原组数一半以上、往返压力中心间距中位数不超过 3 mm 时考虑替换。还要求至少 3 组间距不超过 3 mm，其子集中位数与候选差不超过 10%。每次留出整组，用其余组预测该组两种原时间读数，两项平均绝对误差都要下降，均值降幅至少 10%，且 μ 改变量超过 0.01。只有脆筒通过，8 组中两项误差的平均值由 0.1614 降到 0.1377。两种读数来自相同采集，筛选也用到了留出结果。它衡量组间一致性，不能证明真实误差降低了同样的幅度。

**按压**　用 [共旋有限元模板](corotated.json) 复核 6 件实体软体，固定 E、ν、代理几何、接触及指端行程校正。用局部极分解求旋转，遇到单元翻转、反力不单调或求解不收敛时停止，不外推。相对 1 N 的行程误差不计基准点。纸杯蛋糕和豆腐覆盖 1–3 N，第三轮平均绝对误差分别由 0.1304 变为 0.1301 mm、由 0.678 增至 0.867 mm。海绵、捏捏玩具、香蕉毛绒玩具、小面包只解到约 1.15、1.30、1.56、2.28 N。这些上限只描述模板求解范围。实物 E 保持原值，薄塑料杯继续用薄壳近似。本次只核对准静态压入，没有验证整手动态接触或真实损伤。

**高度**　41 轮记录中，对同手指、同速且与硬桌面标定横向间距不超过 5 mm、姿态差不超过 5° 的记录，用初始净空减去到 1.5 N 的指端行程。13 件有重复读数。高度差包含落点、滚动和残余形变等影响，不能直接换算为未受力高度或永久形变。

**材料与损伤**　[同类压缩来源](compression_sources.json)记录试样和假设。三种果蔬按[原接触模型](https://arxiv.org/html/2610.11221)保持 E/(1−ν²) 不变，未重新测量 E。21 个可变形候选的 K、G 均由等效 E、ν 换算。两项[损伤区间](damage_evidence.json)扩大仿真覆盖范围，不能把其他夹爪或压板载荷直接当成本件单指损伤力。

## 第三版参数复核（历史）

[逐件对照页](evidence.html)可切换 52 件物体，查看[滑动分组和按压记录](observations.json)、采用值与损伤依据。与上一版相比，6 件仿真物调整食指摩擦，1 件实物调整等效模量，3 件实物更新损伤情景。其余保留原值。没有新增真机实验或整手仿真验证。

- **食指摩擦**　五批记录共 133 组。猕猴桃两批的 5 组不合并，小面包信号不足。22 件有历史参考且至少有 3 组可用，逐组留出时，16 件的其余组中位数比参考值更接近留出组。逐物体等权平均绝对误差分别为 0.096 和 0.289。这里只检查筛选后的重复性，不能解释为第三版相对第二版的精度增益。
- **形变**　14 件实物共 41 轮按压。逐件保留力与指端行程，行程含指腹和支撑等影响。对 7 件实物软体，用前两轮在不扣除指端行程与扣除共享参考两种假设下，最小化较大的均方误差。实体用已有有限元响应曲线，薄杯用侧压薄壳近似。在两种假设下，第三轮平均绝对误差都下降、较大误差至少下降 10%、候选不在搜索边界且没有已知不可逆形变风险时才更新。第三轮参与筛选，不能作为独立验证。
- **薄塑料杯**　标称 8 mm/s、1.75–3 N，等效 E 从 144.17 调为 117.77 MPa。第三轮行程平均绝对误差在不扣参考时由 0.850 降至 0.556 mm，扣共享参考时由 0.292 降至 0.243 mm。超出载荷区间、改变壁厚或换接触位置需重估。其他 6 件实物保留原值。泊松比仍为假设，E 的敏感性跨度只反映不同校正、几何或材料假设的影响。
- **损伤**　[文献与适用条件](damage_evidence.json)只用于设置模拟情景。草莓改为 2–10 N，苹果 11–25 N，香蕉 3–20 N，香蕉上限保留旧值。薯片有断裂，纸托仅见回弹，不能把三帧单指读数、腕力峰值或可恢复折弯直接认作永久损伤阈值。其余 49 件保留数值。原 15 件默认沿用旧范围，`phone15.py eval --asset-damage` 可选用当前范围，此开关本身不启用损伤判定。原软体的形变判据不变。

## 52 件仿真输入

[汇总 CSV](simulation.csv) 和 [逐件配置](simulation/) 使用同一份清单。按物体 ID 读取 `asset_paths.genesis`，旧配置有记录时保存在 `source_genesis`。使用随包四面体时读配置中的 `tetrahedral_genesis`，以对应体积换算密度。21 套是候选软体，原训练划分、评测软体名单和默认摩擦随机化不变。用 `phone15.py eval --asset-friction` 可选用实物摩擦。

- [几何积分](mass_properties.json) 给出物理网格坐标系内的体积和质量分布假设。逐件配置的 `identification` 含质心（m）及绕质心的惯量张量（kg·m²）。改变原点或坐标轴时须同步变换。仿真器自行计算惯量时不会自动使用这些字段。空壳采用表面近似，网球采用 [Cross 的空心球系数](https://www.physics.sydney.edu.au/~cross/PUBLICATIONS/31.%20Spin.pdf)。按当前网格与质量补齐 11 项密度，另校正 9 项，含 3 项舍入差。等效密度仅适用于当前模型。
- 食指滑动摩擦有 23 件往返配对候选、1 件沿用旧样品、1 件单组试用。14 件按相近表面取中位数，排除原测试集、冲突和单组记录。4 款面包与大果冻改用[项目手指接触先验](../../docs/dataset_48_contact_friction_mapping_v1.json)，其余 8 件沿用参考。类比结果是低置信度初值，来源和取值跨度见 `contact_index`。静摩擦和桌面摩擦未独立标定。
- 1–3 N 按压下，海绵和软捏捏玩具采用原留出误差更低的等效 E，分别为 13.65 和 11.40 kPa。小面包可能有永久形变，保留旧值。ν 仍为假设。果蔬的[同类统计](../../docs/squash_class_properties_v1.csv)仅用于复核或描述类别差异。梨、橘子、猕猴桃和豆腐保留原始量尺和称重，尺寸待核对。
- 饮料罐照片标注 330 mL，旧网格外体积仅约 254 mL。参考 [Crown 同容量标准罐](https://www.crowncork.com/beverage-packaging/products/beverage-cans/113oz-330ml-standard)，发布模型采用估计直径 66 mm，保留高度 116 mm 和称重 347.25 g。贴图对比、留出投影与 IoU 仍对应原始拟合。纸盒和香蕉玩具仅调整展示视角。[塑料碗](bowl/)沿用 PRL 原几何，材质改为青绿色，保留 [MIT 许可](bowl/LICENSE)。

## 本批 8 件实物

点击预览图查看各留出视角的实拍、初始投影和优化投影。点击物体名下载 GLB。E 单位为 kPa，ν 为假设区间中点。

| 预览 | 实物 | 沿用 ID 或新增 | 称重 g | 食指 μ | E | ν |
|---|---|---|---:|---:|---:|---:|
| [<img src="views/Strawberry/preview.jpg" width="152" alt="草莓">](views/Strawberry/comparison.jpg) | [草莓](phone_mesh/Strawberry/Strawberry.glb) | 012_strawberry | 21.75 | 0.792 | — | — |
| [<img src="views/pear/preview.jpg" width="152" alt="梨">](views/pear/comparison.jpg) | [梨](phone_mesh/pear/pear.glb) | new_05 | 299.39 | 0.296 | — | — |
| [<img src="views/Biscuit_carton/preview.jpg" width="152" alt="饼干纸盒">](views/Biscuit_carton/comparison.jpg) | [饼干纸盒](phone_mesh/Biscuit_carton/Biscuit_carton.glb) | new_09 | 80.09 | 0.435 | — | — |
| [<img src="views/thin_plastic_cup/preview.jpg" width="152" alt="薄塑料杯">](views/thin_plastic_cup/comparison.jpg) | [薄塑料杯](phone_mesh/thin_plastic_cup/thin_plastic_cup.glb) | new_13 | 11.44 | 0.692 | 117768.73 | 0.36 |
| [<img src="views/Cupcake/preview.jpg" width="152" alt="纸杯蛋糕">](views/Cupcake/comparison.jpg) | [纸杯蛋糕](phone_mesh/Cupcake/Cupcake.glb) | new_27 | 64.85 | 0.914 | 538.31 | 0.25 |
| [<img src="views/Stuffed_toy/preview.jpg" width="152" alt="香蕉毛绒玩具">](views/Stuffed_toy/comparison.jpg) | [香蕉毛绒玩具](phone_mesh/Stuffed_toy/Stuffed_toy.glb) | new_28，原毛绒兔 | 38.53 | 0.907（暂用） | 14.22 | 0.22 |
| [<img src="views/Aluminum_beverage_can/preview.jpg" width="152" alt="含内容物饮料罐">](views/Aluminum_beverage_can/comparison.jpg) | [铝饮料罐](phone_mesh/Aluminum_beverage_can/Aluminum_beverage_can.glb) | ext_007_empty_can，原空罐 | 347.25 | 0.326 | — | — |
| [<img src="views/Spray_bottle/preview.jpg" width="152" alt="喷雾瓶">](views/Spray_bottle/comparison.jpg) | [喷雾瓶](phone_mesh/Spray_bottle/Spray_bottle.glb) | phone_spray_bottle，新增 | 52.50 | 0.381 | — | — |

## 使用与限制

- 本批模型在 [phone_mesh](phone_mesh) 下，每件有带纹理的 GLB、OBJ/MTL 和贴图、闭合 PLY、称重与尺寸、辨识明细和 Genesis 参数。以米为单位，GLB 的 +Y 向上，物理网格和 OBJ 的 +Z 向上。模型采用包围盒中心为原点。
- 运行时读当前清单的 asset_paths。旧资产依次在 root_path 相对目录和仓库根目录解析。原始文件与参考摩擦保留用于追溯，交互选用值见 interaction_candidates.json 的 selected。食指 μ 来自 1222_friction_1 的滑动记录，不能直接用于静摩擦或桌面。玩具只有一组有效往返。梨的等效密度约 2115 kg/m³，尺寸与质量仍需复核。
- 1222_press_index 只约束相应载荷下的等效响应。薄杯的结果依赖壁厚与侧压模型，蛋糕的结果受包装、接触位置及参考选择影响。四面体文件含 vertices_m 和 tetrahedra。蛋糕和玩具的四面体来自 press_proxy.ply，薄杯用原薄壳。三者均通过静态网格检查，尚未验证整手 FEM 抓取。
- 除草莓外，另外 6 件替换物沿用历史仿真损伤区间，含内容物饮料罐与旧空罐差别尤其大。喷雾瓶使用坚固物体类别的 15–40 N 占位区间。没有用这些值标注实测损伤或新软体的形变阈值。
- 当前 27 件实物中有 25 件选用食指滑动候选值，包含试用值。猕猴桃和小面包保留参考值。7 件软体候选包括厨房海绵、小面包、捏捏玩具、豆腐及上表 3 件。原 phone15 评测仍使用原来的 3 件软体。

## 校验与完整导出

在仓库根目录使用项目 Python 环境。新增 8 件可直接读取。完整导出还需要 Git LFS 中的 51 件历史底包，脚本会核对旧版校验和、最新清单、全部资产路径与导出的 ZIP。

```bash
git lfs pull --include="dataset_release/51/*.zip"
.venv/bin/python dataset_release/52/verify_package.py
.venv/bin/python dataset_release/52/verify_package.py --export outputs/dataset_52_physics_v4.zip
```

解压后以 dataset_release/52/manifest.json 为准。历史快照仅用于追溯。解出全部几何后可在仓库运行 `.venv/bin/python dataset_release/52/mass_properties.py --check` 复核积分。依次运行目录内的 build.py、gallery.py、verify_package.py 可从仓库中的精简记录重建并校验发布配置、清单和网页。若保留各批本地估计报告、桌面标定和按压原始状态，可用 `.venv/bin/python dataset_release/52/extract_records.py --check` 对照精简记录。有原始压入报告、代理几何及项目依赖时可用 `.venv/bin/python dataset_release/52/match_law.py --workers 2` 重新生成共旋模板，再重新生成清单和网页。交互文件的 press 保留历史拟合，当前取值看 selected 和 press_selection。需要重新从本地成果打包时，两个脚本均可指定 --mesh outputs/phone_mesh/batch_v12，build.py 还需 --physics outputs/phone_physics/captures_1222_friction_1_v2。原始手机视频、遥操作记录与中间缓存不随仓库分发。
