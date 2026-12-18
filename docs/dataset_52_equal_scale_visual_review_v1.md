> **更新：**上一版果蔬贴图和部分材质颜色存在绘图错误，请使用 [修正后说明与图片](dataset_52_visual_repair_v1.md)。

# 52 个候选物体：等比例外形审阅

基于 [52 物体最新清单](dataset_52_damage_review_v2.json)，用同一正交视角、同一像素／米比例绘制所有候选。每格左侧是同一个 XHand 右手零位模型，右侧是当前候选物体；图中的 100 mm 标尺也采用相同比例。物体可能绕竖直轴转动以便观看，未单独缩放。XHand 并排位置不是实际抓取姿态。

- [52 个物体总览](../docs_figs/dataset_52_equal_scale_v1/00_all_52_equal_scale.png)
- [局部易损：18 个](../docs_figs/dataset_52_equal_scale_v1/01_local.png)
- [薄壁与脆弱结构：12 个](../docs_figs/dataset_52_equal_scale_v1/02_fragile.png)
- [坚固物体：10 个](../docs_figs/dataset_52_equal_scale_v1/03_rigid.png)
- [柔软可压缩：12 个](../docs_figs/dataset_52_equal_scale_v1/04_soft.png)

每格尺寸是图中显示的可视网格在原资产坐标系的 XYZ 包围盒，质量是离线清单候选；两者并非实物测量。食品纸盒和陶瓷马克杯是最新清单中的替代**候选**，本图不会自动确定是否采用替代。

最新的餐盒约 238×245×82 mm、洗护瓶约 79×43×242 mm、食品纸盒约 72×164×213 mm，与之前的 48 物体图使用的模型不同。粗蛋卷的包围盒宽度受倾斜影响，不等于实际卷径；旧外形检查时卷身直径约 17 mm。

渲染使用资产表面网格及可用纹理；透明、玻璃、金属效果仅作外观示意。橡胶鸭使用 Newton 软体外表面及示意黄色，网球使用源模型的 60 mm 球体及示意颜色。部分 Squash 网格的视觉与模拟表面包围盒存在毫米以内差异；木块视觉网格实测约 73.2×72.9×145 mm，清单记录约 75.6×75.3×145 mm，横向相差约 2.4 mm，本图显示视觉网格实测值，未调整模型。

[逐物体绘图检查记录](../docs_figs/dataset_52_equal_scale_v1/manifest.json)；[可复现绘图脚本](../scripts/render_52_equal_scale_v1.py)。
