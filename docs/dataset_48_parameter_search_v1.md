# 新参数下抓取姿态与力度搜索

汇总时间：2026-12-10 12:19 +0800。

独立仿真，未接入训练。刚体每个目标力测试选定中心邻近 9 个位置；软体按各组设定测试固定位置或位置网格。新增刚体按来源使用单凸包或强制多凸分解；接触真实性均尚未验证。
“抓住”是仿真接触和抬升判据；刚体搜索还要求保持阶段位移和旋转较小，软体使用另一套判据，两者不可直接比较。阈值是经验设定的虚拟损伤，不是实物破坏测试。
力度列为食指和中指目标力，拇指目标为两倍；目标力不是实际接触力。

损伤判定使用连续 3 个 60 Hz 样本，排除 settle。假设每根手指的合力落在一个区域，单指最大持续力是区域持续力的下界，三指合力的最大持续值是上界；低于阈值的上界意味着该代理保守地未触发，下界高于阈值意味着已触发，二者之间为不确定。仅覆盖三指力且是离散采样，手指同时覆盖多个区域时下界不成立；也不保证其他机器人部位接触、亚采样峰值或真实材料安全。

| 物体 | 搜索组 | 力度 N | 样例数 | 抓住 | 低阈值保守未触发 | 低阈值不确定 | 中阈值保守未触发 | 高阈值保守未触发 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 玻璃杯 | [glass_cup](../outputs/risk_mvp/dataset48_parameter_search_v1/glass_cup/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 玻璃杯 | [glass_cup](../outputs/risk_mvp/dataset48_parameter_search_v1/glass_cup/summary.json) | 2 | 9 | 8 | 8 | 0 | 8 | 8 |
| 玻璃杯 | [glass_cup](../outputs/risk_mvp/dataset48_parameter_search_v1/glass_cup/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 玻璃杯 | [glass_cup_refine](../outputs/risk_mvp/dataset48_parameter_search_v1/glass_cup_refine/summary.json) | 1.5 | 9 | 7 | 7 | 0 | 7 | 7 |
| 玻璃杯 | [glass_cup_refine](../outputs/risk_mvp/dataset48_parameter_search_v1/glass_cup_refine/summary.json) | 2.25 | 9 | 6 | 6 | 0 | 6 | 6 |
| 玻璃杯 | [glass_cup_refine](../outputs/risk_mvp/dataset48_parameter_search_v1/glass_cup_refine/summary.json) | 2.5 | 9 | 1 | 1 | 0 | 1 | 1 |
| 番茄汤罐头 | [tomato_can](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can/summary.json) | 2 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄汤罐头 | [tomato_can](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄汤罐头 | [tomato_can](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can/summary.json) | 4 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄汤罐头 | [tomato_can_alt](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_alt/summary.json) | 4 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄汤罐头 | [tomato_can_alt](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_alt/summary.json) | 5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄汤罐头 | [tomato_can_alt](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_alt/summary.json) | 6 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄汤罐头 | [tomato_can_alt2](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_alt2/summary.json) | 5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄汤罐头 | [tomato_can_alt2](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_alt2/summary.json) | 6 | 9 | 1 | 1 | 0 | 1 | 1 |
| 番茄汤罐头 | [tomato_can_mu08_control](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_mu08_control/summary.json) | 4 | 9 | 5 | 5 | 0 | 5 | 5 |
| 番茄汤罐头 | [tomato_can_mu08_control](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_mu08_control/summary.json) | 5 | 9 | 2 | 2 | 0 | 2 | 2 |
| 番茄汤罐头 | [tomato_can_mu08_control](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_mu08_control/summary.json) | 6 | 9 | 5 | 5 | 0 | 5 | 5 |
| 李子 | [plum](../outputs/risk_mvp/dataset48_parameter_search_v1/plum/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 李子 | [plum](../outputs/risk_mvp/dataset48_parameter_search_v1/plum/summary.json) | 1 | 9 | 1 | 0 | 1 | 1 | 1 |
| 李子 | [plum](../outputs/risk_mvp/dataset48_parameter_search_v1/plum/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 苹果 | [apple](../outputs/risk_mvp/dataset48_parameter_search_v1/apple/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 苹果 | [apple](../outputs/risk_mvp/dataset48_parameter_search_v1/apple/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 苹果 | [apple](../outputs/risk_mvp/dataset48_parameter_search_v1/apple/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 苹果 | [apple_refine](../outputs/risk_mvp/dataset48_parameter_search_v1/apple_refine/summary.json) | 2 | 9 | 0 | 0 | 0 | 0 | 0 |
| 苹果 | [apple_refine](../outputs/risk_mvp/dataset48_parameter_search_v1/apple_refine/summary.json) | 2.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 苹果 | [apple_refine](../outputs/risk_mvp/dataset48_parameter_search_v1/apple_refine/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄 | [tomato_fruit](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_fruit/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄 | [tomato_fruit](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_fruit/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 番茄 | [tomato_fruit](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_fruit/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 金枪鱼罐头 | [tuna_can](../outputs/risk_mvp/dataset48_parameter_search_v1/tuna_can/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 金枪鱼罐头 | [tuna_can](../outputs/risk_mvp/dataset48_parameter_search_v1/tuna_can/summary.json) | 2 | 9 | 0 | 0 | 0 | 0 | 0 |
| 金枪鱼罐头 | [tuna_can](../outputs/risk_mvp/dataset48_parameter_search_v1/tuna_can/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 空冰淇淋脆筒 | [ice_cream_cone_multiconvex](../outputs/risk_mvp/dataset48_parameter_search_v1/ice_cream_cone_multiconvex/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 空冰淇淋脆筒 | [ice_cream_cone_multiconvex](../outputs/risk_mvp/dataset48_parameter_search_v1/ice_cream_cone_multiconvex/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 空冰淇淋脆筒 | [ice_cream_cone_multiconvex](../outputs/risk_mvp/dataset48_parameter_search_v1/ice_cream_cone_multiconvex/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 纸筒 | [paper_tube_multiconvex](../outputs/risk_mvp/dataset48_parameter_search_v1/paper_tube_multiconvex/summary.json) | 0.5 | 9 | 6 | 6 | 0 | 6 | 6 |
| 纸筒 | [paper_tube_multiconvex](../outputs/risk_mvp/dataset48_parameter_search_v1/paper_tube_multiconvex/summary.json) | 1 | 9 | 7 | 0 | 7 | 7 | 7 |
| 纸筒 | [paper_tube_multiconvex](../outputs/risk_mvp/dataset48_parameter_search_v1/paper_tube_multiconvex/summary.json) | 1.5 | 9 | 6 | 0 | 1 | 6 | 6 |
| 香蕉 | [expand_new_01](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_01/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 香蕉 | [expand_new_01](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_01/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 香蕉 | [expand_new_01](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_01/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 橙子 | [expand_new_03](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_03/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 橙子 | [expand_new_03](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_03/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 橙子 | [expand_new_03](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_03/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 猕猴桃 | [expand_new_04](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_04/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 猕猴桃 | [expand_new_04](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_04/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 猕猴桃 | [expand_new_04](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_04/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 梨 | [expand_new_05](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_05/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 梨 | [expand_new_05](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_05/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 梨 | [expand_new_05](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_05/summary.json) | 3 | 9 | 2 | 0 | 2 | 2 | 2 |
| 茄子 | [expand_new_07](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_07/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 茄子 | [expand_new_07](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_07/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 茄子 | [expand_new_07](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_07/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 彩椒 | [expand_new_08](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_08/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 彩椒 | [expand_new_08](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_08/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 彩椒 | [expand_new_08](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_08/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 薄纸盒 | [expand_new_09](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_09/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 薄纸盒 | [expand_new_09](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_09/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 薄纸盒 | [expand_new_09](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_09/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 小食品盒 | [expand_new_18](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_18/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 小食品盒 | [expand_new_18](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_18/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 小食品盒 | [expand_new_18](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_18/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 木块 | [expand_new_19](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_19/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 木块 | [expand_new_19](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_19/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 木块 | [expand_new_19](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_19/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 塑料机器人玩具 | [expand_new_20](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_20/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 塑料机器人玩具 | [expand_new_20](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_20/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 塑料机器人玩具 | [expand_new_20](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_20/summary.json) | 3 | 9 | 1 | 1 | 0 | 1 | 1 |
| 洗护瓶 | [expand_new_21](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_21/summary.json) | 0.75 | 9 | 0 | 0 | 0 | 0 | 0 |
| 洗护瓶 | [expand_new_21](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_21/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 洗护瓶 | [expand_new_21](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_21/summary.json) | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| 空薄塑料瓶 | [nonconvex_expand_new_11](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_11/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 空薄塑料瓶 | [nonconvex_expand_new_11](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_11/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 空薄塑料瓶 | [nonconvex_expand_new_11](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_11/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 薄塑料杯 | [nonconvex_expand_new_13](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_13/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 薄塑料杯 | [nonconvex_expand_new_13](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_13/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 薄塑料杯 | [nonconvex_expand_new_13](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_13/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 粗蛋卷 | [nonconvex_expand_new_14](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_14/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 粗蛋卷 | [nonconvex_expand_new_14](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_14/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 粗蛋卷 | [nonconvex_expand_new_14](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_14/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 薄壁花盆 | [nonconvex_expand_new_16](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_16/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 薄壁花盆 | [nonconvex_expand_new_16](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_16/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 薄壁花盆 | [nonconvex_expand_new_16](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_16/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 马克杯 | [nonconvex_expand_new_23](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_23/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 马克杯 | [nonconvex_expand_new_23](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_23/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 马克杯 | [nonconvex_expand_new_23](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_23/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 笔筒 | [nonconvex_expand_new_24](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_24/summary.json) | 0.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 笔筒 | [nonconvex_expand_new_24](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_24/summary.json) | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| 笔筒 | [nonconvex_expand_new_24](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_24/summary.json) | 1.5 | 9 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_previous_fixed_hand](../outputs/risk_mvp/dataset48_parameter_pilot_v2/cupcake_fixed_hand/summary.json) | 2.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_previous_fixed_hand](../outputs/risk_mvp/dataset48_parameter_pilot_v2/cupcake_fixed_hand/summary.json) | 3 | 1 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_previous_fixed_hand](../outputs/risk_mvp/dataset48_parameter_pilot_v2/cupcake_fixed_hand/summary.json) | 3.5 | 1 | 1 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/cupcake_gentle/summary.json) | 2.9 | 1 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/cupcake_gentle/summary.json) | 3.2 | 1 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/cupcake_gentle/summary.json) | 3.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/cupcake_gentle/summary.json) | 3.8 | 1 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_alt](../outputs/risk_mvp/dataset48_parameter_search_v1/cupcake_alt/summary.json) | 2.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_alt](../outputs/risk_mvp/dataset48_parameter_search_v1/cupcake_alt/summary.json) | 3 | 1 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_alt](../outputs/risk_mvp/dataset48_parameter_search_v1/cupcake_alt/summary.json) | 3.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 杯子蛋糕 | [cupcake_grid](../outputs/risk_mvp/dataset48_parameter_search_v1/cupcake_grid/summary.json) | 3.5 | 9 | 4 | 0 | 0 | 0 | 0 |
| 编织面包 | [bread_previous_old_mesh](../outputs/risk_mvp/dataset48_parameter_pilot_v2/bread_batch_replays/bread_braid/v8_parameters_old_mesh/summary.json) | 1.5 | 2 | 2 | 0 | 0 | 0 | 1 |
| 编织面包 | [bread_previous_old_mesh](../outputs/risk_mvp/dataset48_parameter_pilot_v2/bread_batch_replays/bread_braid/v8_parameters_old_mesh/summary.json) | 2 | 2 | 1 | 0 | 0 | 0 | 0 |
| 编织面包 | [bread_previous_old_mesh](../outputs/risk_mvp/dataset48_parameter_pilot_v2/bread_batch_replays/bread_braid/v8_parameters_old_mesh/summary.json) | 2.5 | 2 | 1 | 0 | 0 | 0 | 0 |
| 编织面包 | [bread_previous_old_mesh](../outputs/risk_mvp/dataset48_parameter_pilot_v2/bread_batch_replays/bread_braid/v8_parameters_old_mesh/summary.json) | 3 | 2 | 2 | 0 | 0 | 0 | 0 |
| 编织面包 | [bread_previous_old_mesh](../outputs/risk_mvp/dataset48_parameter_pilot_v2/bread_batch_replays/bread_braid/v8_parameters_old_mesh/summary.json) | 3.5 | 2 | 2 | 0 | 0 | 0 | 0 |
| 编织面包 | [bread_previous_old_mesh](../outputs/risk_mvp/dataset48_parameter_pilot_v2/bread_batch_replays/bread_braid/v8_parameters_old_mesh/summary.json) | 4 | 2 | 2 | 0 | 0 | 0 | 0 |
| 编织面包 | [bread_braid_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/bread_braid_gentle/summary.json) | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 编织面包 | [bread_braid_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/bread_braid_gentle/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 编织面包 | [bread_braid_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/bread_braid_gentle/summary.json) | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| 编织面包 | [bread_braid_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/bread_braid_gentle/summary.json) | 2.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 厨房海绵 | [sponge_soft_v2](../outputs/risk_mvp/dataset48_parameter_search_v1/sponge_soft_v2/summary.json) | 0.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 厨房海绵 | [sponge_soft_v2](../outputs/risk_mvp/dataset48_parameter_search_v1/sponge_soft_v2/summary.json) | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 厨房海绵 | [sponge_soft_v2](../outputs/risk_mvp/dataset48_parameter_search_v1/sponge_soft_v2/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 豆腐块 | [tofu_soft](../outputs/risk_mvp/dataset48_parameter_search_v1/tofu_soft/summary.json) | 0.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 豆腐块 | [tofu_soft](../outputs/risk_mvp/dataset48_parameter_search_v1/tofu_soft/summary.json) | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 豆腐块 | [tofu_soft](../outputs/risk_mvp/dataset48_parameter_search_v1/tofu_soft/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_gentle_baseline](../outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_gentle/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_gentle_baseline](../outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_gentle/summary.json) | 2.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_gentle_baseline](../outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_gentle/summary.json) | 3.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_gentle_beta003](../outputs/risk_mvp/dataset48_parameter_search_v1/jelly_gentle_beta003/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_gentle_beta003](../outputs/risk_mvp/dataset48_parameter_search_v1/jelly_gentle_beta003/summary.json) | 2.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_gentle_beta003](../outputs/risk_mvp/dataset48_parameter_search_v1/jelly_gentle_beta003/summary.json) | 3.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_smooth32_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/jelly_smooth32_gentle/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_smooth32_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/jelly_smooth32_gentle/summary.json) | 2.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_smooth32_gentle](../outputs/risk_mvp/dataset48_parameter_search_v1/jelly_smooth32_gentle/summary.json) | 3.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_smooth32_60hz](../outputs/risk_mvp/dataset48_parameter_search_v1/jelly_smooth32_60hz/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_smooth32_60hz](../outputs/risk_mvp/dataset48_parameter_search_v1/jelly_smooth32_60hz/summary.json) | 2.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 大果冻 | [jelly_smooth32_60hz](../outputs/risk_mvp/dataset48_parameter_search_v1/jelly_smooth32_60hz/summary.json) | 3.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 天然沐浴海绵 | [soft_expand_new_26](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_26/summary.json) | 0.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 天然沐浴海绵 | [soft_expand_new_26](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_26/summary.json) | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 天然沐浴海绵 | [soft_expand_new_26](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_26/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 小毛绒兔 | [soft_expand_new_28_retry](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_28_retry/summary.json) | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 橡胶鸭 | [soft_expand_new_29](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_29/summary.json) | 0.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 橡胶鸭 | [soft_expand_new_29](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_29/summary.json) | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 橡胶鸭 | [soft_expand_new_29](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_29/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 软解压球 | [soft_expand_new_32](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_32/summary.json) | 0.5 | 1 | 0 | 0 | 0 | 0 | 0 |
| 软解压球 | [soft_expand_new_32](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_32/summary.json) | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 软解压球 | [soft_expand_new_32](../outputs/risk_mvp/dataset48_parameter_search_v1/soft_expand_new_32/summary.json) | 1.5 | 1 | 0 | 0 | 0 | 0 | 0 |

低阈值下，抓住数减去“保守未触发”和“不确定”才是触发数；中、高阈值未计入保守未触发的样例可能触发，也可能不确定。各组包含不同设置或重复运行，所有计数只针对有限搜索，不是独立样本意义上的泛化成功率。
逐样例位置、实际力上下界和单元翻转抽样见 [机器可读结果](../outputs/risk_mvp/dataset48_parameter_search_v1/analysis.json)。

## 刚体未通过判据的排查

以下“抬起且保持三指接触”尚未检查相对手部位移和旋转，不能直接当作稳定抓取；接近时就触碰表示闭合前已有接触。

| 物体 | 搜索组 | 样例 | 闭合前已接触 | 抬起且保持三指接触 | 通过完整判据 |
|---|---|---:|---:|---:|---:|
| 玻璃杯 | [glass_cup](../outputs/risk_mvp/dataset48_parameter_search_v1/glass_cup/summary.json) | 27 | 0 | 18 | 8 |
| 玻璃杯 | [glass_cup_refine](../outputs/risk_mvp/dataset48_parameter_search_v1/glass_cup_refine/summary.json) | 27 | 0 | 27 | 14 |
| 番茄汤罐头 | [tomato_can](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can/summary.json) | 27 | 0 | 0 | 0 |
| 番茄汤罐头 | [tomato_can_alt](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_alt/summary.json) | 27 | 0 | 0 | 0 |
| 番茄汤罐头 | [tomato_can_alt2](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_alt2/summary.json) | 18 | 0 | 5 | 1 |
| 番茄汤罐头 | [tomato_can_mu08_control](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_can_mu08_control/summary.json) | 27 | 0 | 26 | 12 |
| 李子 | [plum](../outputs/risk_mvp/dataset48_parameter_search_v1/plum/summary.json) | 27 | 0 | 3 | 1 |
| 苹果 | [apple](../outputs/risk_mvp/dataset48_parameter_search_v1/apple/summary.json) | 27 | 0 | 0 | 0 |
| 苹果 | [apple_refine](../outputs/risk_mvp/dataset48_parameter_search_v1/apple_refine/summary.json) | 27 | 0 | 8 | 0 |
| 番茄 | [tomato_fruit](../outputs/risk_mvp/dataset48_parameter_search_v1/tomato_fruit/summary.json) | 27 | 0 | 6 | 0 |
| 金枪鱼罐头 | [tuna_can](../outputs/risk_mvp/dataset48_parameter_search_v1/tuna_can/summary.json) | 27 | 0 | 0 | 0 |
| 空冰淇淋脆筒 | [ice_cream_cone_multiconvex](../outputs/risk_mvp/dataset48_parameter_search_v1/ice_cream_cone_multiconvex/summary.json) | 27 | 0 | 0 | 0 |
| 纸筒 | [paper_tube_multiconvex](../outputs/risk_mvp/dataset48_parameter_search_v1/paper_tube_multiconvex/summary.json) | 27 | 0 | 24 | 19 |
| 香蕉 | [expand_new_01](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_01/summary.json) | 27 | 0 | 0 | 0 |
| 橙子 | [expand_new_03](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_03/summary.json) | 27 | 0 | 6 | 0 |
| 猕猴桃 | [expand_new_04](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_04/summary.json) | 27 | 0 | 1 | 0 |
| 梨 | [expand_new_05](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_05/summary.json) | 27 | 0 | 5 | 2 |
| 茄子 | [expand_new_07](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_07/summary.json) | 27 | 18 | 0 | 0 |
| 彩椒 | [expand_new_08](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_08/summary.json) | 27 | 0 | 0 | 0 |
| 薄纸盒 | [expand_new_09](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_09/summary.json) | 27 | 21 | 0 | 0 |
| 小食品盒 | [expand_new_18](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_18/summary.json) | 27 | 0 | 0 | 0 |
| 木块 | [expand_new_19](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_19/summary.json) | 27 | 27 | 0 | 0 |
| 塑料机器人玩具 | [expand_new_20](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_20/summary.json) | 27 | 0 | 3 | 1 |
| 洗护瓶 | [expand_new_21](../outputs/risk_mvp/dataset48_parameter_search_v1/expand_new_21/summary.json) | 27 | 21 | 3 | 0 |
| 空薄塑料瓶 | [nonconvex_expand_new_11](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_11/summary.json) | 27 | 27 | 0 | 0 |
| 薄塑料杯 | [nonconvex_expand_new_13](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_13/summary.json) | 27 | 21 | 2 | 0 |
| 粗蛋卷 | [nonconvex_expand_new_14](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_14/summary.json) | 27 | 0 | 0 | 0 |
| 薄壁花盆 | [nonconvex_expand_new_16](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_16/summary.json) | 27 | 24 | 0 | 0 |
| 马克杯 | [nonconvex_expand_new_23](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_23/summary.json) | 27 | 23 | 0 | 0 |
| 笔筒 | [nonconvex_expand_new_24](../outputs/risk_mvp/dataset48_parameter_search_v1/nonconvex_expand_new_24/summary.json) | 27 | 27 | 0 | 0 |

蛋糕网格试验的抓住样例中，环境 0 的单指连续三次采样力代理达到 38.26 N；食指目标力为 3.5 N。这是仿真的冲量估计，可能与接触数值和控制有关，未证明真机能产生同样的力或真实蛋糕损坏；应优先检查力读数与控制。

## 果冻单元稳定性

在确认尺寸和 218 g 候选下，对比原平滑网格、提高阻尼、减少网格表面细分；均为数值诊断，未替换原资产。默认每 5 个控制周期抽样；`jelly_smooth32_60hz` 是独立重运行，每个控制周期抽样。它和低频采样并非对同一条轨迹的重分析，差异可能来自运行间变化，不可归因于抽样频率。均未检查每个物理子步，因此未看到翻转不保证其间没有翻转。

| 对照 | 食指目标力 N | 抓住 | 抽样最多翻转单元 | 抽样最小体积比 |
|---|---:|---|---:|---:|
| `jelly_gentle_baseline` | 1.5 | 否 | 0 | 0.3870 |
| `jelly_gentle_baseline` | 2.5 | 否 | 0 | 0.1417 |
| `jelly_gentle_baseline` | 3.5 | 否 | 1 | -0.0397 |
| `jelly_gentle_beta003` | 1.5 | 否 | 0 | 0.4706 |
| `jelly_gentle_beta003` | 2.5 | 否 | 0 | 0.2341 |
| `jelly_gentle_beta003` | 3.5 | 否 | 1 | -0.2956 |
| `jelly_smooth32_gentle` | 1.5 | 否 | 0 | 0.5972 |
| `jelly_smooth32_gentle` | 2.5 | 否 | 0 | 0.4845 |
| `jelly_smooth32_gentle` | 3.5 | 否 | 0 | 0.1556 |
| `jelly_smooth32_60hz` | 1.5 | 否 | 0 | 0.5888 |
| `jelly_smooth32_60hz` | 2.5 | 否 | 0 | 0.3111 |
| `jelly_smooth32_60hz` | 3.5 | 否 | 1 | -0.2344 |

罐头和玻璃等刚体姿态搜索采用邻近单一朝向，手指力目标未必等于执行器真实能力。`tomato_can_mu08_control` 是摩擦 0.8 的反事实对照，其余使用 v8 摩擦候选；对照没有更改候选参数。`bread_previous_old_mesh` 使用旧面包网格，其 FEM / 手摩擦为 0.88 / 0.88；新候选网格的对照使用 0.968 / 0.8，指腹有效摩擦相同但地面摩擦可能不同。

新增的 24 个非软体中，14 个有单凸包候选；另 10 个已有非凸表面候选，不能等同于资产缺失。非凸资产使用强制多凸分解时仍需逐项确认碰撞几何；餐盒和金属文具盒含多个源碰撞部件，暂未作为单刚体自动合并。任何刚体碰撞模型都不能验证薄壁的压瘪或破裂。[逐物体资产检查](../outputs/risk_mvp/dataset48_parameter_search_v1/rigid_asset_coverage.json)。
脆筒单凸包在轴线上的 4 个抽样点均为碰撞内部；强制分解的 15 个凸体在这 4 点均为空。这只检查少量点位，不等于整个空腔或实际手指接触已验证。[空腔点检查](../outputs/risk_mvp/dataset48_parameter_search_v1/cone_cavity_probe.json)。
纸筒强制分解得到 7 个凸体，轴线 4 个抽样点均为空；同样不能据此确认壁厚和手指接触。[纸筒点检查](../outputs/risk_mvp/dataset48_parameter_search_v1/tube_cavity_probe.json)。

相关代码：[刚体搜索](../scripts/search_48_rigid_pose_force.py) · [软体与翻转检查](../scripts/verify_48_soft_inversion.py) · [结果汇总](../scripts/report_48_parameter_search_v1.py)。软体各组的完整参数在各自 `summary.json` 的 `config` 中。[参数读回核查](../outputs/risk_mvp/dataset48_parameter_search_v1/parameter_readback_audit.json) 对刚体检查重置后的质量、接触摩擦；对软体检查配置质量、弹性模量和按求解器规则计算的指腹接触摩擦，并非现实测量。

`soft_expansion_progress.json` 中需要关注的原始运行状态：new_28 timeout_420s（单环境重试已有结果）。
