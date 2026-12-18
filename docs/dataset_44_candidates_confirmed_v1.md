# 44 个物体：当前离线清单

用户确认将塑料碗加入原 43 个物体；[44 个物体的数据](dataset_44_candidates_confirmed_v1.json)中，原 43 项与之前一致，均未接入运行。各物体参数来源和资产副本见[资产与参数台账](dataset_44_asset_parameter_register_v1.md)。

最新的离线资产选择见 [43 个物体：Genesis 修复](dataset_43_genesis_repaired_v1.md)；本文件保留选择前的历史记录。

Genesis 导入、落地和代表性软体加载结果见 [44 个物体验证记录](dataset_44_genesis_validation_v1.md)；该检查并非真机标定或完整抓取验证。

塑料碗来自 [PRL 仿真资产](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/plastic_bowl)：尺寸 172 × 172 × 76 mm、质量 150 g、源 MuJoCo 碰撞滑动摩擦系数 0.6。它是刚体模型，不需要 E、泊松比等软体参数；接触摩擦尚不是 XHand 配对实测值。

损伤力 **16–60 N** 参考玻璃杯，由用户确认，是经验候选而非实测。该刚体模型不直接模拟弯曲或破裂。MuJoCo 编译和 Genesis 基础落地检查已通过，XHand 抓取仍未验证。

源 XML 为碗的可视材料指定均匀浅灰色（RGBA 0.74、0.74、0.74、1），因此模型的源设定本身不是彩色贴图。[之前的等比例图](../docs_figs/dataset_softvtbench_screen_v1/plastic_bowl_vs_xhand.png)为外形对比图，尚未验证渲染器与原 MuJoCo 的材质完全一致。
