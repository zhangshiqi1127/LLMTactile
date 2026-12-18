# 44 个物体：Genesis 导入与基础动力学检查

独立场景运行，不修改旧训练配置。以下是 **2 mm 落地、1 s 静置**的基础诊断，不代表真实标定、手部接触或抓取测试。

当前结果：35 个基础检查通过，9 个需排查，0 个未运行。

软体使用存档四面体、候选 E / ν / 密度和线性共转模型；每 0.05 s 抽样检查单元体积比，不能排除采样之间的翻转。刚体显式写入候选质量；单 OBJ 测试使用凸包，可能封闭杯口等空腔。没有验证所有独立视觉贴图。

| 物体 | 表示 | 结果 | 关键观测 |
|---|---|---|---|
| 草莓 | 软体 | 需排查 | 最小体积比 -150；翻转最多 354 个；动力学异常 |
| 桃子 | 软体 | 基础检查通过 | 最小体积比 0.836；翻转最多 0 个 |
| 柠檬 | 软体 | 基础检查通过 | 最小体积比 0.835；翻转最多 0 个 |
| 李子 | 软体 | 基础检查通过 | 最小体积比 0.418；翻转最多 0 个 |
| 纸杯 | 刚体 | 基础检查通过 | 末段速度 0.48 mm/s |
| 玻璃杯 | 刚体 | 基础检查通过 | 末段速度 0.54 mm/s |
| 陶瓷马克杯（替代陶瓷茶杯） | 刚体 | 基础检查通过 | 末段速度 0.02 mm/s |
| 灯泡 | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |
| 网球 | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |
| 番茄汤罐头 | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |
| 肉桂卷 | 软体 | 基础检查通过 | 最小体积比 0.809；翻转最多 0 个 |
| 编织面包 | 软体 | 基础检查通过 | 最小体积比 0.888；翻转最多 0 个 |
| 凯撒面包 | 软体 | 基础检查通过 | 最小体积比 0.938；翻转最多 0 个 |
| 芝麻面包圈 | 软体 | 基础检查通过 | 最小体积比 0.901；翻转最多 0 个 |
| 香蕉 | 软体 | 基础检查通过 | 最小体积比 0.729；翻转最多 0 个 |
| 苹果 | 软体 | 基础检查通过 | 最小体积比 0.897；翻转最多 0 个 |
| 橙子 | 软体 | 基础检查通过 | 最小体积比 0.57；翻转最多 0 个 |
| 猕猴桃 | 软体 | 需排查 | 导入构建失败；未完整运行 1 s；RuntimeError: The order of vertices in the tetrahedral elements is not correct. Please check the input mesh or the FEM solver implementation. |
| 梨 | 软体 | 基础检查通过 | 最小体积比 0.908；翻转最多 0 个 |
| 番茄 | 软体 | 需排查 | 最小体积比 -1.16；翻转最多 4 个；动力学异常 |
| 茄子 | 软体 | 需排查 | 最小体积比 -10.7；翻转最多 4 个；动力学异常 |
| 彩椒 | 软体 | 需排查 | 最小体积比 -1.95；翻转最多 12 个；动力学异常 |
| 饼干食品纸盒（替代薄纸盒） | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |
| 薄塑料餐盒 | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |
| 薄塑料杯 | 刚体 | 基础检查通过 | 末段速度 0.06 mm/s |
| 粗蛋卷 | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |
| 空冰淇淋脆筒 | 刚体 | 基础检查通过 | 末段速度 0.03 mm/s |
| 金枪鱼罐头 | 刚体 | 基础检查通过 | 末段速度 0.24 mm/s |
| 小食品盒 | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |
| 木块 | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |
| 洗护瓶 | 刚体 | 基础检查通过 | 末段速度 0.04 mm/s |
| 金属文具盒 | 刚体 | 基础检查通过 | 末段速度 0.23 mm/s |
| 马克杯 | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |
| 厨房海绵 | 软体 | 基础检查通过 | 最小体积比 0.646；翻转最多 0 个 |
| 杯子蛋糕 | 软体 | 基础检查通过 | 最小体积比 0.934；翻转最多 0 个 |
| 小毛绒兔 | 软体 | 基础检查通过 | 最小体积比 0.802；翻转最多 0 个 |
| 大果冻 | 软体 | 基础检查通过 | 最小体积比 0.96；翻转最多 0 个 |
| 豆腐块 | 软体 | 基础检查通过 | 最小体积比 0.845；翻转最多 0 个 |
| 蘑菇 | 软体 | 需排查 | 最小体积比 -0.745；翻转最多 4 个；动力学异常 |
| 胡萝卜 | 软体 | 基础检查通过 | 最小体积比 0.968；翻转最多 0 个 |
| 玉米 | 软体 | 需排查 | 已构建，但动力学检查中止；未完整运行 1 s；ValueError: degenerate FEM reference elements |
| 火龙果 | 软体 | 需排查 | 最小体积比 -0.869；翻转最多 2 个；动力学异常 |
| 空铝饮料罐（候选） | 刚体 | 需排查 | 末段速度 0.00 mm/s；未观察到下落，需检查根部是否固定 |
| 塑料碗 | 刚体 | 基础检查通过 | 末段速度 0.00 mm/s |

## 边界与后续

- 候选摩擦取自其他数据集或仿真设定，落地试验不能验证 XHand 接触摩擦；损伤力未参与测试。
- 软体使用密度和体积决定的实际质量；原类别质量与其可能有差异，逐项记录于 `summary.json`。软体尚未计算质量加权质心速度，不能据此判定是否完全静止。
- USD 多部件和可开口形状即使落地稳定，也不能据此证明铰链、内腔碰撞或薄壁变形正确。
- 真机匹配、手指按压及抓取载荷下的稳定性尚待单独测试；静置不翻转不代表抓取不会翻转。

[完整结果和逐项路径](../outputs/risk_mvp/dataset44_genesis_validation_v1/summary.json)；[复现脚本](../scripts/validate_44_genesis_v1.py)。

## 独立候选复测

以下是独立的诊断候选，未覆盖 44 物体原始资产和参数。软体代理网格以体素近似原表面并匹配总体积，会改变局部细节；保留原视觉资产。

| 物体 | 候选 | 1 s 测试结果 |
|---|---|---|
| 空铝饮料罐 | 固定主部改为自由关节 | 通过基础检查（[记录](../outputs/risk_mvp/dataset44_genesis_validation_v1_can_freebody/ext_007_empty_can/result.json)） |
| 猕猴桃 | 1 mm 体素重网格 | 通过基础检查；最小体积比 0.345（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v1/new_04/result.json)） |
| 草莓 | 1 mm 体素重网格 | 翻转最多 9 个单元（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v1/012_strawberry/result.json)） |
| 草莓 | 2 mm 体素重网格 | 翻转最多 2 个单元（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_strawberry_v2/012_strawberry/result.json)） |
| 番茄 | 2 mm 体素重网格 | 无翻转；最小体积比 0.058，存在接近塌缩单元（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v2/new_06/result.json)） |
| 茄子 | 2 mm 体素重网格 | 通过基础检查；最小体积比 0.459（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v2/new_07/result.json)） |
| 彩椒 | 2 mm 体素重网格 | 通过基础检查；最小体积比 0.790（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v2/new_08/result.json)） |
| 蘑菇 | 2 mm 体素重网格 | 通过基础检查；最小体积比 0.268（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v2/ext_001_mushroom/result.json)） |
| 玉米 | 2 mm 体素重网格 | 通过基础检查；最小体积比 0.912（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_corn_v1/ext_003_corn/result.json)） |
| 火龙果 | 2 mm 体素重网格 | 翻转最多 4 个单元（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_dragonfruit_v1/ext_006_dragonfruit/result.json)） |
| 草莓 | 2 mm 重网格、3 次 Newton 迭代及线搜索 | 翻转最多 3 个单元（[记录](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_strawberry_v2_newton3/012_strawberry/result.json)） |

草莓另以 2 ms 步长复测，原网格和 1 mm、2 mm 代理仍出现翻转；stable Neo-Hookean 在当前 Genesis 隐式求解下编译失败，不能算作可用修复。番茄代理未翻转但存在接近塌缩单元。候选网格差异见 [草莓与猕猴桃](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v1/geometry_audit.json)、[其他果蔬](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v2/geometry_audit.json)、[玉米](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_corn_v1/geometry_audit.json)和[火龙果](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_dragonfruit_v1/geometry_audit.json)。

## 小位移加载

苹果、杯子蛋糕和果冻各进行一次固定底部、上部在 0.5 s 内压下 1 mm 的受控位移测试，再保持 0.5 s。它不包含手指、接触力或破坏过程；采样检查同样为 20 Hz。

| 物体 | 结果 | 最小体积比 |
|---|---|---|
| 苹果 | pass | 0.955（[记录](../outputs/risk_mvp/dataset44_genesis_validation_v1_soft_press/new_02/result.json)） |
| 杯子蛋糕 | pass | 0.884（[记录](../outputs/risk_mvp/dataset44_genesis_validation_v1_soft_press/new_27/result.json)） |
| 大果冻 | pass | 0.956（[记录](../outputs/risk_mvp/dataset44_genesis_validation_v1_soft_press/new_30/result.json)） |
