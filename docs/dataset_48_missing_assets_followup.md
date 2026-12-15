# 缺失资产补查与软体路线更正

2026-12-08。本文更新 [上一轮筛查](dataset_48_asset_screening.md) 中关于空脆筒、纸筒及软体的结论。资源检索存在边界，下面的“未找到”不等于证明所有开放资源都没有。

## 当前软体路线：可以继续使用

用户的理解正确。当前正式 16 个物体中的 4 个软面包使用 [Objaverse 外观](../risk_mvp/objaverse_assets.py) 和 [SoftVTBench 糕点材料参数](../configs/v1/softvtbench_materials.json)：`soft_collect.py` 明确列出面包与糕点参数的对应关系。`soft_grasp.py` 将对应表面体素化、填充和重建，交由 Genesis 使用 FEM；[soft_appearance.py](../risk_mvp/soft_appearance.py) 另行制作带纹理的 VLM 外观。这个项目既有流程可以作为新软体几何的起点，但不能保证所有新模型无需修复即可通过四面体化和抓取检查。

更正：上一轮把“本地 `softvt_shapes` 只是 SoftVTBench 演示节点凸包，且不具备官方原始软体体网格”表述成了扩充软体的整体障碍；这忽略了当前四个面包使用的 Objaverse + 材料参数路线。前者是特定文件质量和来源问题，并不排除后者。SoftVTBench archive 对受限资产目录仍禁止下载／镜像，参数文件可作为现有项目已记录的仿真配置参考，注意区分代码许可和各资产许可。

参数适用范围：SoftVTBench 的糕点 E、ν、密度是糕点仿真参数，拿去做海绵、毛绒玩具等可以作为**初始仿真范围或敏感性分析的参考**，不能声称是这些物体的实测材料。当前 [soft_collect.py](../risk_mvp/soft_collect.py) 的破坏力阈值也是人为设定，且与 E 的取样相关；用于论文时需如实说明，避免将设定的相关性当作真实物理规律。弹性、损伤阈值、摩擦应分别有来源、假设和后续校准计划。

## 本轮查找和具体结果

- [Objaverse / Sketchfab 甜品包](https://sketchfab.com/3d-models/low-poly-sweets-pack-f29161d77b4f4c799f24d6ced5c3905c)：作者 arekusandoru.kurobe、CC BY，原包已下载至 `objaverse/sweets_pack/source.glb`，并拆出两个独立**空脆筒外观**：`derived_Cone_low_Ice_cream3_0.glb`、`derived_Horn_low_Ice_cream2_0.glb`。已检查可读取及外观；两者均为低多边形模型、源尺度尚待确认、表面非水密，是否可生成薄壳碰撞及发生破坏尚未检查。脆筒几何有了，不等于脆性物理有了。
- 纸筒：本次新增自行程序生成的示例 `procedural/paper_tube/source.glb`，长 100 mm、外径 50 mm、壁厚 1.5 mm，水密环形网格。尺寸是**假设**，不是测量，也没有纸筒屈曲、质量或损坏参数；它证明简单外形可作为起点，不等于真实纸筒或已通过碰撞。
- 已下载 [海绵](https://sketchfab.com/3d-models/sponge-97aee64edf0c4521b82416f3b30c61ce)、[毛绒兔](https://sketchfab.com/3d-models/low-poly-bunny-plush-toy-b997d8f591904c028726ea8794e051f7)、[杯子蛋糕扫描](https://sketchfab.com/3d-models/extra-chocolate-marshmallow-cupcake-43b8a378e7a74898855fe0075215aa48) 的 Objaverse 原始 GLB，均为来源页面列示 CC BY；各自作者、URL、校验摘要记录在 `metadata.json`。三者只有外观，不带软体体网格或实测物性。海绵和兔子风格化；兔子源坐标约 28×45×32 mm，单位未经验证，不能直接判断真实大小；蛋糕可能包含奶油与纸托等多种材料，均质软体只是近似。
- [候选预览](../docs_figs/asset_screening_v1/07_new_candidates.png)。预览独立缩放，不能比较尺寸。
- 除 YCB、Objaverse、GSO、SoftVTBench 外，此前已查 Grab3D、DeformableGym、PokeFlex、DefGraspSim、Lightwheel-YCB、GRIP、projectsim、RFW-S；本轮继续查 Sketchfab 对应单品及甜品包。PokeFlex 需申请，SoftVTBench archive 相关目录受限，RFW-S 尚未开放，DefGraspSim 的示例网格链接指向外部下载；这些不能直接算作已经取得可用模型。
- 粗蛋卷和大号膨化棒：尚未找到已确认适用、开源可取得的独立模型。网上可找到收费模型和组合装饰，不能据此宣称“没有模型”。

## 当前建议

| 原目标 | 建议 | 状态和限制 |
|---|---|---|
| 纸筒 | 保留；先用程序生成的中空纸筒，再按真实纸筒实测尺寸修订 | 有几何原型；屈曲和损伤未建模。 |
| 空脆筒 | 保留；使用甜品包拆出的空脆筒之一 | 有风格化几何；须确定实际尺寸与破坏模型。 |
| 粗蛋卷 | 暂保留为优先目标；若真实实物尺寸或建模工作不合适，可改为小号薄壁花盆 | 没有已确认独立蛋卷模型；已有 GSO 花盆视觉候选，但原始是塑料花盆，不能将其参数称作陶瓷实测。 |
| 大号膨化棒 | 建议替换成薄壁花盆；若花盆已替换蛋卷，则改为不同形状的一次性泡沫餐盒 | 花盆有几何候选；泡沫餐盒可参考已下载的餐盒外形，材料和易损特性仍须新建。避免将同一物体算两次。 |
| 软体 | 参考既有路线，从海绵、毛绒玩具、杯子蛋糕等日常外形扩展 | 3 个视觉候选已下载；完整 8 个新增软体尚未确定，也未验证 FEM。 |

替代物是建议，保留原定四大类和每类新增 8 个的目标；需最终确认 32 个具体物体时再去重并处理已有 16 个的类别重叠。
