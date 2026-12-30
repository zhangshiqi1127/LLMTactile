# hundred-K · 绿色方块碰撞几何与通用抓姿

每轮 59 件各 48 次，E 原首抓判据，k=8，不重试、不判损。未评测测试集。
E v5 同摆放已有记录 2297/2832（81.11%），居中物体沿用 J。
K 最佳为第 5 轮，拿稳 2349/2832（82.94%），变化 +52 次（+1.84 个百分点）。原 E 保留。

| 轮次 | 拿稳 | 成功率 | 零成功物体 | 全候选不可行 | 复用 | 新仿真 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2319 | 81.89% | 1 | 79 | 2136 | 696 |
| 2 | 2337 | 82.52% | 1 | 70 | 96 | 2736 |
| 3 | 2339 | 82.59% | 1 | 54 | 1608 | 1224 |
| 4 | 2341 | 82.66% | 1 | 49 | 384 | 2448 |
| 5 | 2349 | 82.94% | 1 | 30 | 2136 | 696 |

每件满分 48，仅列出有支座或成功次数变化的物体。

| 物体 | E v5 | K 最佳 | 变化 | 最佳版失败分类 |
|---|---:|---:|---:|---|
| 编织面包 | 31 | 23 | -8 | never_touched 16、lost_lift 7、lost_close 1、lost_hold 1 |
| 凯撒面包 | 32 | 37 | +5 | never_touched 5、lost_lift 4、no_lift 1、lost_hold 1 |
| 芝麻面包圈 | 26 | 26 | +0 | lost_hold 9、lost_lift 12、no_lift 1 |
| 胡萝卜 | 48 | 45 | -3 | never_touched 3 |
| 玉米 | 48 | 46 | -2 | never_touched 2 |
| 番茄 | 46 | 48 | +2 |  |
| 茄子 | 37 | 39 | +2 | no_lift 6、never_touched 1、lost_close 1、lost_hold 1 |
| 粗蛋卷 | 12 | 38 | +26 | lost_lift 5、lost_close 4、lost_hold 1 |
| 黑板擦 | 46 | 43 | -3 | never_touched 5 |
| 衣夹 | 36 | 43 | +7 | lost_hold 3、lost_lift 2 |
| 耳机包装盒 | 42 | 40 | -2 | never_touched 1、lost_hold 3、lost_lift 4 |
| 固体胶 | 6 | 8 | +2 | no_lift 33、lost_hold 7 |
| 鼠标 | 40 | 39 | -1 | never_touched 7、table 1、lost_hold 1 |
| 不透明水瓶 | 42 | 35 | -7 | lost_close 13 |
| 抽纸 | 44 | 47 | +3 | lost_close 1 |
| 充电宝 | 46 | 42 | -4 | never_touched 1、lost_hold 5 |
| 螺丝刀 | 28 | 31 | +3 | lost_lift 11、never_touched 4、table 2 |
| 小饼干 | 0 | 18 | +18 | lost_lift 22、lost_hold 5、pre_touch 1、table 1、lost_close 1 |
| 双铃闹钟 | 43 | 44 | +1 | pre_touch 3、lost_hold 1 |
| 糖果铁盒 | 41 | 43 | +2 | no_lift 5 |
| 伸缩卷尺 | 47 | 48 | +1 |  |
| 向日葵摆件 | 21 | 24 | +3 | lost_close 3、lost_lift 19、lost_hold 2 |
| 苹果 | 46 | 47 | +1 | lost_close 1 |
| 香蕉 | 40 | 42 | +2 | lost_lift 2、never_touched 1、lost_close 2、table 1 |
| 灯泡 | 19 | 18 | -1 | lost_lift 25、lost_hold 3、lost_close 2 |
| 薯片筒 | 45 | 48 | +3 |  |
| 咖啡纸盒 | 43 | 48 | +5 |  |
| 袋装饼干 | 34 | 28 | -6 | never_touched 6、lost_lift 13、lost_hold 1 |
| 单片薯片 | 46 | 36 | -10 | lost_lift 8、lost_hold 3、lost_close 1 |
| 猕猴桃 | 42 | 44 | +2 | never_touched 4 |
| 小面包 | 41 | 42 | +1 | never_touched 6 |
| 漱口水瓶 | 45 | 47 | +2 | lost_hold 1 |
| 陶瓷马克杯（替代陶瓷茶杯） | 38 | 48 | +10 |  |
| 橘子 | 45 | 47 | +2 | never_touched 1 |
| 金属文具盒 | 46 | 47 | +1 | never_touched 1 |
| 洗护瓶 | 39 | 42 | +3 | lost_hold 2、lost_close 1、lost_lift 2、never_touched 1 |
| 草莓 | 23 | 20 | -3 | lost_lift 8、lost_hold 7、never_touched 9、no_lift 3、table 1 |
| 香蕉毛绒玩具 | 42 | 34 | -8 | lost_close 5、lost_lift 2、lost_hold 2、table 3、pre_touch 1、never_touched 1 |
| 豆腐块 | 37 | 40 | +3 | never_touched 7、lost_hold 1 |

完整数据在 5090 的 `outputs/risk_mvp/hundred_K`。K 策略 `5b8be0898e0b054207233b456883ecfb69bbc26a69bf9fe8fca7d56f76bfaa92`。
