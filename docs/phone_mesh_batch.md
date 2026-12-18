# 手机重建 · 九件物体开发集复查

2026-12-16，采用手机照片和视频。在项目根目录运行

```bash
./reconstruct --batch --jobs 5 Coffee_Box Cookie Mini_bread Mouthwash Sponge Squeeze_toy bulb chip_tube pencil_case
```

本次 [总览](../outputs/phone_mesh/batch_v2/index.html) · [批量模型包](../outputs/phone_mesh/batch_v2/assets.zip) · [详细数据](../outputs/phone_mesh/batch_v2/summary.json) · [使用说明](../scripts/phone_mesh/README.md)

## 版本与对照

- 每个物体的 v1 为原始自动路径。咖啡盒、饼干、漱口水、海绵、灯泡、薯片筒、笔盒七件未完成配准。小面包和捏捏乐可导出，但存在尺寸偏差、局部形状丢失及贴图拉伸，未选作交付。
- v2 和 v3 共用各自的人工标注、尺寸、形状提示及 37 个邻近视频检查帧。v2 用轮廓与关键点配准。v3 增加照片到视频的特征校正，只有两侧训练帧均通过匹配和轮廓检查才采用。两版的形状优化独立于最后的纹理配准。批次编号和物体版本号独立递增。
- 下表的初始与拟合是 v3 内部使用相同相机、相同贴图素材的几何对照。后两列 NCC 是 v2 和 v3 两个版本各自最终表面上的局部高频灰度相关性。各物体内先平均检查帧，再对物体等权平均。更高的 IoU 与 NCC 代表更好的二维一致性。补色率按有效 UV 像素统计，和实际表面积不一定成正比。

| 物体 | 检查帧 | 初始 IoU | 拟合 IoU | v2 NCC | v3 NCC | 补色率 |
|---|---:|---:|---:|---:|---:|---:|
| [Coffee_Box](../outputs/phone_mesh/Coffee_Box_v3/viewer.html) | 3 | 94.86% | 95.60% | 0.064 | 0.372 | 0.74% |
| [Cookie](../outputs/phone_mesh/Cookie_v3/viewer.html) | 4 | 90.83% | 91.60% | 0.405 | 0.415 | 1.90% |
| [Mini_bread](../outputs/phone_mesh/Mini_bread_v3/viewer.html) | 4 | 89.67% | 93.24% | 0.230 | 0.404 | 7.46% |
| [Mouthwash](../outputs/phone_mesh/Mouthwash_v3/viewer.html) | 6 | 92.28% | 93.05% | 0.257 | 0.305 | 2.72% |
| [Sponge](../outputs/phone_mesh/Sponge_v3/viewer.html) | 3 | 97.58% | 98.19% | 0.765 | 0.765 | 9.29% |
| [Squeeze_toy](../outputs/phone_mesh/Squeeze_toy_v3/viewer.html) | 4 | 89.32% | 90.27% | 0.222 | 0.222 | 5.29% |
| [bulb](../outputs/phone_mesh/bulb_v3/viewer.html) | 4 | 91.87% | 92.11% | 0.432 | 0.432 | 0.00% |
| [chip_tube](../outputs/phone_mesh/chip_tube_v3/viewer.html) | 5 | 95.15% | 96.37% | 0.464 | 0.582 | 0.39% |
| [pencil_case](../outputs/phone_mesh/pencil_case_v3/viewer.html) | 4 | 94.01% | 94.44% | 0.564 | 0.564 | 4.15% |
| 等权均值 | 37 | 92.84% | 93.88% | 0.378 | 0.451 | 3.55% |

几何拟合降低了平均轮廓误差，但 v3 内部初始模型的平均 NCC 为 0.462，拟合后为 0.451。纹理改善主要来自跨视角配准。由于相同材料在开发中经反复复查，不能视为独立测试，暂无跨未知物体的自动成功率或毫米级误差结论。

## 建模假设和限制

- 宽、深、高是本地正交轴的包围盒尺寸，受输入值约束。缺失的深度分别按漱口水瓶 58、灯泡 59、薯片筒 69、捏捏乐 57 mm 估计。灯泡按横放方向。质量留空，未设物理属性。
- 捏捏乐侧面和足部几何由融合形体近似，侧面还有接缝。透明瓶体用不透明外壳和实拍贴图表现。灯泡螺纹用环纹近似。咖啡盒、笔盒和饼干袋未还原内部或开合结构，海绵与面包部分缺失面采用对称或邻域补色。
- 全部模型使用 3072 × 1536 贴图。逐个从磁盘重读 GLB、OBJ 和 PLY，检查单位、尺寸、拓扑、自交与纹理，校验 GLB 留出重投影。逐个验证离线页的模型切换、视角控制和三组图像。回归测试共 13 项，其中 3 项为本批新增。
- 后续评测应另收不参与开发的物体，分开记录无提示、只给尺寸、加姿态与轮廓提示、加特征校正的结果。报告失败率、人工标注量与独立拍摄视角误差，并用独立三维参考检查曲面误差。
