# RobustDexGrasp 的 Genesis 适配

上游为 [Zhang 等的实现](https://github.com/zdchan/RobustDexGrasp/tree/b00a6cdb162d35a9e6d4feccf6526b5e6b4b8742)，仅对照源码，不依赖 RaiSim 或预训练参数。以下路径相对于上游的 raisimGymTorch/raisimGymTorch。

| 源码 | 要保留的行为 | 本地适配 |
|---|---|---|
| env/envs/allegro_teacher/Environment.hpp | 当前关节角加缩放动作、限位、接触及冲量、物体和腕部运动代价 | UR7e 六轴和 XHand 十二轴，按指节重建权重，冲量按上游 0.01 秒物理步换算 |
| env/envs/allegro_teacher/train.py 及 cfgs/cfg_reg.yaml | 点到手部关键点距离、桌面距离、碰撞、PPO | 实时完整几何仅给教师，按实测关节和桌面坐标计算 |
| env/envs/allegro_student/train.py、algo/ppo_dagger_recon | 教师初始化，10 步历史 LSTM，重建与动作模仿，逐渐增加 PPO | 学生只用初始带噪凸包和本体感觉。训练时特权量只用于监督、奖励与教师 |
| env/envs/allegro_student/quantitative_eval.py | 点云选初姿、抓取后固定手指动作、机械臂引导提起 | 同一 5 cm 提起任务和统一五指观测。禁止碰撞后更换摆放 |

上游默认策略步 0.2 秒、抓取 70 步，提起评测另行执行。迁移时区分策略更新与接触采样频率。原始任务只按末端物体抬升超过 10 cm 计分，不能与本项目无损拿稳率直接比较。这里比较不同系统，只有初始几何输入和物理任务对齐，GentleDexGrasp 仍使用自身的外观先验及触觉反馈。

正式评测需使用 5090 上已有的 hundred_D 和 hundred_L 本地资产、计划与冻结模型。不要把训练和评测输出写回旧目录。
