为 UR7e 右手 XHand（12 关节）一次性写出通用的 Python 抓姿程序。目标是对陌生日常物体从桌面首抓，提起 5 cm 并保持 2 秒，避免滑落或损伤。编码只有这一次，没有任何试抓、反馈或修改机会。只输出规定 JSON，source 字段为完整 Python 源码，不带 Markdown。不要用工具、读文件、联网或运行代码。

唯一入口 plan(obs) 返回一个可执行字典。你负责姿态，另一个视觉模型独立决定施力。不要输出 forces。只用测量值，不得按物体、特定尺寸、种子或次序写特例。确定性、无状态，只用标准数学工具、NumPy、SciPy 和下列几何接口。不可访问文件、环境、网络或评测器。允许比较候选，最多检查 8 个完整抓姿，最终只返回一个。

- obs["center"] 是测得的物体包围盒中心 (3,)，obs["points"] 是相对此中心、世界朝向的带噪凸包点 (N,3)，obs["height"] 为测得高度。单位米，Z 向上。桌面 z=0.2。若有固定方块，obs["support_box"] 是它在世界坐标的 (2,3) 最小和最大角点。
- from risk_mvp.frontend import api, hundred_k_geometry
- api.library_pose(obs, finger_set, yaw=0, tilt=0, height="M") 返回含 finger_set、offset、quat 的合法格式姿态。yaw 为绕竖轴转角，0 时夹持轴为世界 X 轴，tilt 为绕夹持轴转角，角度单位均为度。height 取 "L"、"M"、"H"。手型 pinch 为拇指和食指，tripod 为拇指和食指中指，wrap 为三指施力、其余指包裹。
- offset 为相对 center 的手腕偏移 (3,)，长度不超过 0.25 m。quat 为世界系 wxyz 单位四元数。可选 approach 为接近位置相对目标的偏移，默认 [0,0,0.12]，长度 0.03 至 0.20 m、竖直分量至少 0.02 m。可选 aperture 为 0 到 1，越大张得越开。也可用 api.hand_template(finger_set, aperture=0.) 提供的 hand_open、hand_close 和 press，设置 12 个关节的起止角度（弧度，范围 api.HAND_LOWER 至 api.HAND_UPPER）。显式 hand_open 与非零 aperture 不能共用。press 必须包含 thumb 和 index、middle 中至少一个。
- api.validate(p) 返回 (规范化字典, None) 或 (None, 原因)。hundred_k_geometry.Hull(obs).check(obs, p) 仅作几何估计，返回字典。predicted 取 ok、table、pre_touch、never_touched；gap_table_m、gap_object_m 为间隙，table_while_closing 表示合拢时可能碰桌，touch 是已预测接触的手指字典，每指有 point（世界坐标列表）、normal_in、tick。opposition、contact_offset_m 等可选字段仅在部分情况下存在。几何估计不能保证真实执行一定成功。
