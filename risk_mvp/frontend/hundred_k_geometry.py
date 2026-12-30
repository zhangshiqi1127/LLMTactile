"""E 的物体凸包保持不变。用固定支座的世界坐标边界检查手与环境的间隙。"""
from unittest.mock import patch

import numpy as np

from risk_mvp.frontend import kin, surface_check


class Block:
    def __init__(self, bounds):
        self.low, self.high = np.asarray(bounds, float)
        self.table_z = self.low[2]

    def gap(self, xyz):
        """桌面和方块并集的有符号间隙，负值表示侵入。"""
        d = np.maximum(self.low - xyz, xyz - self.high)
        box = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0)
        return np.minimum(xyz[:, 2] - self.table_z, box)

    def vertical_gap(self, xyz, margin=0.0):
        """沿竖直进手路径可下移的距离。负值表示还需抬高。"""
        xy = xyz[:, :2]
        outside = np.maximum(self.low[:2] - xy, xy - self.high[:2])
        over = (outside <= margin).all(axis=1)
        support_z = np.where(over, self.high[2], self.table_z)
        return float((xyz[:, 2] - support_z).min())


class Hull(kin.ObjectHull):
    def __init__(self, obs):
        super().__init__(obs)
        self.env = Block(obs["support_box"]) if "support_box" in obs else None
        self.checks = {}

    def normal(self, point, finger=None):
        return super().normal(point)

    def check(self, obs, plan):
        if self.env is None:
            return kin.check(obs, plan, return_contact_pose=True)
        # 只借用逐步进手与合拢检查。物体距离和接触法向仍来自 E 的凸包。
        with patch.object(surface_check, "surface", lambda obs: self):
            return surface_check.check(obs, plan, return_contact_pose=True)


def adapt(source):
    """仅在已校验的 E v5 副本中接入支座几何。候选生成、排序和手型由编码 agent 优化。"""
    changes = [
        (
            "from risk_mvp.frontend import api, grasp_need, kin",
            "from risk_mvp.frontend import api, grasp_need, kin, hundred_k_geometry",
        ),
        ("self.hull = kin.ObjectHull(obs)", "self.hull = hundred_k_geometry.Hull(obs)"),
        ("kin.check(self.obs, p, return_contact_pose=True)", "self.hull.check(self.obs, p)"),
        (
            "gap = float(xyz[:, 2].min() - self.hull.table_z)",
            "gap = float(self.hull.env.gap(xyz).min()) if self.hull.env else float(xyz[:, 2].min() - self.hull.table_z)",
        ),
        (
            "    def table_gap(self, p):",
            """    def table_gap(self, p):
        if self.hull.env:
            points = self.open_points(p) @ kin.quat_mat(p['quat']).T + self.obs['center'] + p['offset']
            return round(self.hull.env.vertical_gap(points), 4)""",
        ),
        (
            "            table = max(0., self.hull.table_z + floor - xyz[:, 2].min())\n            for dx, lift in self.clearances(xyz, axis):",
            """            for dx, lift in self.clearances(xyz, axis):
                if self.hull.env:
                    table = max(0., floor - self.hull.env.vertical_gap(xyz + dx * axis, floor))
                else:
                    table = max(0., self.hull.table_z + floor - xyz[:, 2].min())""",
        ),
        ("if lift <= table:", "if not self.hull.env and lift <= table:"),
        ("if best[0] <= table + 0.004:", "if not self.hull.env and best[0] <= table + 0.004:"),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"E v5 几何接口不匹配 {old}")
        source = source.replace(old, new)
    return source
