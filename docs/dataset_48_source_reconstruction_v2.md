# 48 个物体：参数来源与替换筛查 v2

**独立候选，未接入现有训练或测试。**[机器可读清单](dataset_48_source_reconstruction_v2.json)；[上一版来源和 12 个 Squash 候选](dataset_48_source_reconstruction_v1.md)。

本轮决策：保留原 19；补齐仿真来源 9；直接列入替换候选 2；补查 9；优先寻找替换 9。后两类仍未找到确认可用的完整匹配资产。

这些数量仅是资产及参数来源筛查，不等于运行通过或真实物性准确。所有旧损伤力区间沿用，但替换物体后需重新检查阈值。XHand 接触摩擦字段仍空：下面的 μ 是**来源模拟器中的材料／几何参数**或特定接触材料对，需按 Genesis 规则适配。

## 逐物体清单

| 物体（* 为被替换后的候选） | 大类 | 决策 | 依据或下一步 |
|---|---|---|---|
| 草莓 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 桃子 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 柠檬 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 李子 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 纸杯 | 薄壁与脆弱结构 | 补查 | Genesis 官方抓取示例有纸杯、质量 50 g/刚体链接及统一摩擦 5.0；版权、异常高摩擦和可迁移性待核。 |
| 玻璃杯 | 薄壁与脆弱结构 | 补查 | 已有相近硅胶—玻璃实验，但未找到同一杯子的完整配套仿真参数。 |
| 陶瓷马克杯（替代陶瓷茶杯） * | 薄壁与脆弱结构 | 替换候选（仿真来源） | 以 331 g 陶瓷马克杯替代茶杯；形状不同于茶杯但材质一致，与另一 YCB 杯形态相近。 |
| 灯泡 | 薄壁与脆弱结构 | 优先寻找替换 | 缺少独立灯泡的质量、碰撞及摩擦完整来源；装在灯具内的零件不等于独立资产。 |
| 网球 | 坚固物体 | 补齐（仿真来源） | 使用 dm_control 网球模型的外形、质量和摩擦；为刚体球。 |
| 泡沫块 | 坚固物体 | 补齐（仿真来源） | 已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 源模型是刚体泡沫块，不会发生软体形变；28 g 为此版本模型配置。 |
| 番茄汤罐头 | 坚固物体 | 补齐（仿真来源） | 已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 |
| 鹅蛋（横放） | 坚固物体 | 补查 | ProjectSim 蛋盒有独立蛋壳部件与质量，但整盒摩擦标作纸板；单蛋接触参数未确认。 |
| 肉桂卷 | 柔软可压缩 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 编织面包 | 柔软可压缩 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 凯撒面包 | 柔软可压缩 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 芝麻面包圈 | 柔软可压缩 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 香蕉 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 苹果 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 橙子 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 猕猴桃 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 梨 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 番茄 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 茄子 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 彩椒 | 局部易损 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 饼干食品纸盒（替代薄纸盒） * | 薄壁与脆弱结构 | 替换候选（仿真来源） | 源饼干盒质量 400 g，约 21 cm；为含内容物的刚体食品盒，不可声称模拟空薄纸盒屈曲。 |
| 纸筒 | 薄壁与脆弱结构 | 补查 | PokeFlex 有纸卷质量和压缩曲线，数据需申请，不能把刚度 N/m 直接当 E。 |
| 空薄塑料瓶 | 薄壁与脆弱结构 | 补查 | 已下载 ProjectSim 异丙醇瓶；源模型不是可确认的空水瓶，且为刚体，作为备选。 |
| 薄塑料餐盒 | 薄壁与脆弱结构 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 薄塑料杯 | 薄壁与脆弱结构 | 补查 | PRL 的塑料饮水杯有质量和摩擦，但与原薄塑料杯尺寸、壁性不一致，资产来源许可待核。 |
| 粗蛋卷 | 薄壁与脆弱结构 | 优先寻找替换 | 未找到粗蛋卷独立可抓资产及匹配物性。 |
| 空冰淇淋脆筒 | 薄壁与脆弱结构 | 优先寻找替换 | 空脆筒已有外观候选，缺少对应摩擦和脆性结构参数。 |
| 薄壁花盆 | 薄壁与脆弱结构 | 优先寻找替换 | GSO 有花盆外观，但质量和接触材料配套参数不可靠。 |
| 金枪鱼罐头 | 坚固物体 | 补齐（仿真来源） | 已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 |
| 小食品盒 | 坚固物体 | 补齐（仿真来源） | 已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 |
| 木块 | 坚固物体 | 补查 | PRL 同款 YCB 木块有完整 MuJoCo 属性，但原始约 20.6 cm、729 g；尺寸重量待抓取适配。 |
| 塑料机器人玩具 | 坚固物体 | 优先寻找替换 | 当前机器人玩具的 GSO 质量异常，暂无同类带完整参数且适合的替代。 |
| 洗护瓶 | 坚固物体 | 补齐（仿真来源） | 使用源 USD 尺寸、质量、碰撞及材料表摩擦；Genesis 未验证。 |
| 金属文具盒 | 坚固物体 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 马克杯 | 坚固物体 | 补齐（仿真来源） | 已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 |
| 笔筒 | 坚固物体 | 优先寻找替换 | 笔筒现有几何来自组合场景，质量与摩擦无匹配配套资产。 |
| 厨房海绵 | 柔软可压缩 | 补齐（仿真来源） | 对现有外形借用 NeDO 通用泡沫预设；不是同一实物的物性，密度 250 kg/m³ 的质量需确认。 |
| 天然沐浴海绵 | 柔软可压缩 | 优先寻找替换 | 通用泡沫预设不等于天然沐浴海绵；缺少对应材料来源。 |
| 杯子蛋糕 | 柔软可压缩 | 保留（上一版） | 保留用户已接受的来源候选；非真机标定。 |
| 小毛绒兔 | 柔软可压缩 | 优先寻找替换 | DeformableGym 枕头有 E、ν、质量和摩擦；原始约 33×36 cm，缩小后质量须重算且抓取未通过。 |
| 橡胶鸭 | 柔软可压缩 | 优先寻找替换 | 橡胶鸭为空心结构；NeDO 实心橡胶预设不能直接当作空心鸭的密度和整体响应。 |
| 大果冻 | 柔软可压缩 | 补查 | 已补充 NeDO 果冻仿真预设；旧候选存在空壳和载荷下近塌缩问题，须先修网格并测稳定性。 |
| 豆腐块 | 柔软可压缩 | 补查 | 豆腐有同类样本 E≈26.53/27.08 kPa 及密度参考，但与当前几何、摩擦、ν 未成套验证。 |
| 软解压球 | 柔软可压缩 | 补齐（仿真来源） | 对现有外形借用 NeDO 通用泡沫预设；不是同一实物的物性，密度 250 kg/m³ 的质量需确认。 |

## 本轮补齐和替换的数值

| 原对象 → 候选 | 参数 | 来源及局限 |
|---|---|---|
| 陶瓷茶杯 → 陶瓷马克杯（替代陶瓷茶杯） | 330.60 g；源摩擦 μ=0.35 | [来源](https://huggingface.co/datasets/projectsim/simready-assets/tree/eb84f166d4946dd875f78736f56cffb7770138f1/mug)；以 331 g 陶瓷马克杯替代茶杯；形状不同于茶杯但材质一致，与另一 YCB 杯形态相近。 |
| 网球 | 56 g；源摩擦 μ=0.5 | [来源](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/dog.xml)；使用 dm_control 网球模型的外形、质量和摩擦；为刚体球。 |
| 泡沫块 | 28 g；源摩擦 μ=0.6 | [来源](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/ycbv/foam_brick)；已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 源模型是刚体泡沫块，不会发生软体形变；28 g 为此版本模型配置。 |
| 番茄汤罐头 | 349 g；源摩擦 μ=0.6 | [来源](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/ycbv/tomato_soup_can)；已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 |
| 薄纸盒 → 饼干食品纸盒（替代薄纸盒） | 400 g；源摩擦 μ=0.7 | [来源](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/ycbv/cracker_box)；源饼干盒质量 400 g，约 21 cm；为含内容物的刚体食品盒，不可声称模拟空薄纸盒屈曲。 |
| 金枪鱼罐头 | 171 g；源摩擦 μ=0.6 | [来源](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/ycbv/tuna_fish_can)；已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 |
| 小食品盒 | 100 g；源摩擦 μ=0.7 | [来源](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/ycbv/gelatin_box)；已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 |
| 洗护瓶 | 500.20 g；源摩擦 μ=0.28 | [来源](https://huggingface.co/datasets/projectsim/simready-assets/tree/eb84f166d4946dd875f78736f56cffb7770138f1/shampoo_bottle)；使用源 USD 尺寸、质量、碰撞及材料表摩擦；Genesis 未验证。 |
| 马克杯 | 118 g；源摩擦 μ=0.6 | [来源](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/ycbv/mug)；已核查同名 YCB 仿真模型、质量、碰撞及摩擦。 |
| 厨房海绵 | 47.87 g；材料摩擦 μ=0.8；E=15 kPa；ν=0.25；ρ=250 kg/m³ | [来源](https://github.com/scottstts/NeDO-Web-Sim/blob/574f9d99c3f1283480f7e383a054dbe2345ba957/src/core/types.ts)；对现有外形借用 NeDO 通用泡沫预设；不是同一实物的物性，密度 250 kg/m³ 的质量需确认。 |
| 大果冻 | 66.17 g；材料摩擦 μ=0.5；E=30 kPa；ν=0.44；ρ=1000 kg/m³ | [来源](https://github.com/scottstts/NeDO-Web-Sim/blob/574f9d99c3f1283480f7e383a054dbe2345ba957/src/core/types.ts)；已补充 NeDO 果冻仿真预设；旧候选存在空壳和载荷下近塌缩问题，须先修网格并测稳定性。 |
| 软解压球 | 43.36 g；材料摩擦 μ=0.8；E=15 kPa；ν=0.25；ρ=250 kg/m³ | [来源](https://github.com/scottstts/NeDO-Web-Sim/blob/574f9d99c3f1283480f7e383a054dbe2345ba957/src/core/types.ts)；对现有外形借用 NeDO 通用泡沫预设；不是同一实物的物性，密度 250 kg/m³ 的质量需确认。 |

## 关键来源及取舍

- **[PRL Assets 的 YCB-V 模型](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/ycbv)**：4 个原 YCB 物体、泡沫块及饼干盒的模型在本机 MuJoCo 成功编译；质量与摩擦与各自 MJCF 一致。摩擦是作者仿真估计，非与 XHand 接触的实测值。泡沫块按源刚体模型处理。PRL 代码 MIT，YCB 扫描 CC BY 4.0；随下载保存两者许可。
- **[dm_control 网球](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/dog.xml)**：半径 30 mm、质量 56 g、MuJoCo 滑动摩擦 0.5；独立提取后的原参数模型在 MuJoCo 成功编译，纹理和 Apache-2.0 许可已保存。它替换原 YCB 的网球实例，不改变对象类别。
- **[ProjectSim](https://huggingface.co/datasets/projectsim/simready-assets)**：洗发水瓶与陶瓷马克杯已下载完整 USD 包，验证 USD 打开和实际包围盒；质量为 VLM 估计或材料密度计算，摩擦来自材料表。源引擎为 PhysX，尚未验证 Genesis 动力学。乙醇瓶也已下载，但它不能证明是空水瓶，作为备选。CC BY 4.0，需署名 projectsim by Kaedim。
- **[NeDO-Web-Sim 通用软体预设](https://github.com/scottstts/NeDO-Web-Sim/blob/574f9d99c3f1283480f7e383a054dbe2345ba957/src/core/types.ts)**：将泡沫预设借给海绵和解压球；果冻预设列入补查。预设是通用软件模拟配置，并不是同一物体配套数据集或实测依据，证据弱于配套资产。按当前网格体积计算质量；对应 FEM 网格通过已有正体积静态检查，但尚未以新参数动态验证。
- **[DefGraspSim](https://arxiv.org/abs/2203.11274)**：论文提供 E、ν、ρ、摩擦组合，但官方 34 物体资产下载链接存在访问限制；不能声称已取得或任意将材料组视为日常物体的对应参数。
- **[DeformableGym](https://github.com/dfki-ric/deformable_gym)**：本地已有枕头体网格与软体示例设置，但原几何过大，缩放后质量及抓取尚未确定，故未强行替换毛绒兔。
- **[Genesis 纸杯抓取示例](https://huggingface.co/datasets/Genesis-Intelligence/functional-grasp-demos)**：存在两个纸杯案例，回放给物体每个刚体链接质量 50 g，并给整个场景统一设置摩擦 5.0。作者数据卡未显示明确许可证；参数适配和许可核实前只列备选。
- **[PokeFlex](https://pokeflex-dataset.github.io/)**：纸卷、海绵和毛绒物体有质量、几何及按压数据，完整数据须机构邮箱申请；其 N/m 刚度不能直接作为 E。

## 文件和验证

- 下载文件在 `risk_mvp/assets/expansion_48/` 下 `prl_assets_v1`、`projectsim_reconstruction_v2`、`dm_control_tennis_v1`、`nedo_presets_v1`；这些目录被 Git 忽略，需另行备份。文件及许可证保持在各目录。
- PRL 7 个 YCB 源模型（含作为木块备选的模型）和 dm_control 网球完成原 MuJoCo 编译；其中金枪鱼罐完成 Genesis CPU 场景构建，但 Genesis 提示扭转摩擦未启用，且把源求解器时间常数从 0.004 调为 0.02。3 个 ProjectSim USD 完成打开、包围盒与元数据读取；两种泡沫及果冻现有体网格通过正体积和总体积静态核查。尚未运行新材料的 Genesis 抓取或实时物理验证。
- 复现脚本：`import_prl_reconstruction_v2.py`、`download_projectsim_reconstruction_v2.py`、`import_nedo_material_presets_v2.py`、`build_48_source_reconstruction_v2.py`、`report_48_source_reconstruction_v2.py`。
