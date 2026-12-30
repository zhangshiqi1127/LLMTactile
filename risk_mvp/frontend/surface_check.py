"""hundred-F 的手部几何检查。仅用观测点，距离和坐标均为米。"""
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from risk_mvp.frontend import kin, grasp_need


def centroid(points):
    # 面积均匀采样的表面中心，用于估计力矩臂。不是仿真质心。
    return np.mean(points, axis=0, dtype=float)


class Environment:
    """当前任务为已标定桌面及最多一个固定方块，从独立的环境点恢复有限边界。"""

    def __init__(self, points):
        z = points[:, 2]
        self.table_z = float(np.median(z))
        top = z > self.table_z + 1e-6
        table = points[~top, :2]
        self.low, self.high = table.min(0), table.max(0)
        self.box = None
        if top.any():
            stand = points[top]
            lo, hi = stand.min(0), stand.max(0)
            lo[2] = self.table_z
            self.box = lo, hi

    def gap(self, p):
        """桌体与支座分别取有符号间隙，负数表示侵入。"""
        x, y, z = p.T
        d = np.maximum.reduce(
            (self.low[0] - x, x - self.high[0], self.low[1] - y, y - self.high[1], z - self.table_z)
        )
        if self.box is not None:
            lo, hi = self.box
            b = np.maximum.reduce((lo[0] - x, x - hi[0], lo[1] - y, y - hi[1], lo[2] - z, z - hi[2]))
            d = np.minimum(d, b)
        return d


class Surface:
    """用带噪表面点构造局部距离场。只填封闭内部，保留与外部连通的空腔。"""

    def __init__(self, obs):
        points = np.asarray(obs["points"], float) + obs["center"]
        self.checks = {}
        self.points = points
        self.center = centroid(points)
        self.top_z = float(points[:, 2].max())
        self.env = Environment(obs["env_points"])
        # 接触高度评分以物体所在的支撑面为零点，碰撞则始终用有限的环境几何。
        self.table_z = self.env.table_z
        if self.env.box is not None:
            lo, hi = self.env.box
            if np.all((self.center[:2] >= lo[:2]) & (self.center[:2] <= hi[:2])):
                self.table_z = float(hi[2])
        self.tree = cKDTree(points)
        dist, near = self.tree.query(points, k=6)
        # 局部去噪，按点间距调节封闭采样小孔的半径。保留开放的凹面。
        smooth = 0.5 * (points + points[near].mean(axis=1))
        pitch = self.pitch = max(0.00125, np.ptp(smooth, axis=0).max() / 160)
        radius = np.clip(1.6 * np.quantile(dist[:, -1], 0.90), 2 * pitch, 0.014)
        padding = radius + 3 * pitch
        self.origin = smooth.min(0) - padding
        cells = np.rint((smooth - self.origin) / pitch).astype(int)
        shape = cells.max(0) + 1 + int(np.ceil(padding / pitch))
        empty = np.ones(shape, bool)
        empty[tuple(cells.T)] = False
        field = ndimage.distance_transform_edt(empty) * pitch
        solid = ndimage.binary_fill_holes(field <= radius)
        # 从膨胀后的壳向内退回相同距离，避免把封孔半径误作接触厚度。
        inside = ndimage.distance_transform_edt(solid) * pitch
        field[solid] = radius + 0.5 * pitch - inside[solid]
        self.field = field.astype(np.float32)

    def sdf(self, p):
        ijk = (np.asarray(p) - self.origin) / self.pitch
        return ndimage.map_coordinates(
            self.field, ijk.T, order=1, prefilter=False, mode="constant", cval=0.03
        )

    def normal(self, p, finger=None):
        """拟合邻域切面，朝向接近的指腹。内壁法向不能按到整体中心的方向翻转。"""
        _, ids = self.tree.query(p, k=24)
        patch_points = self.points[ids]
        n = np.linalg.eigh(np.cov(patch_points.T))[1][:, 0]
        step = np.eye(3) * self.pitch
        direction = self.sdf(p + step) - self.sdf(p - step)
        if finger is not None and np.linalg.norm(finger - p) > 1e-6:
            direction = finger - p
        return n if n @ direction >= 0 else -n


# 一次观测下有多个候选及修正步骤。每个 CPU 进程只保留当前观测的距离场。
_last = None


def surface(obs, table_z=None):
    global _last
    key = (obs["points"], obs["center"], obs["env_points"])
    if _last is None or any(a is not b for a, b in zip(key, _last[0])):
        _last = key, Surface(obs)
    return _last[1]


@lru_cache(maxsize=128)
def _bodies(hand, posture):
    parts = hand.body_points(np.asarray(posture))
    bounds = np.cumsum([0] + [len(p) for p in parts.values()])
    return tuple(parts), bounds, np.concatenate(list(parts.values()))


def check(obs, plan, hand=None, table_z=None, *, return_contact_pose=False):
    """保持 kin.check 的调用接口。支座顶仅在其占地内遮挡，table_z 不覆盖环境观测。"""
    hand = hand or kin.model()
    obj = surface(obs)
    opening, closing, press = kin.hand_fields(plan)
    rot = kin.quat_mat(plan["quat"])
    target = obs["center"] + np.asarray(plan["offset"])
    approach = np.asarray(plan.get("approach", (0.0, 0.0, 0.12)))
    # 在同一次观测中，生成与评分常会重复检查相同的姿态。
    key = (
        hand,
        plan["finger_set"],
        tuple(opening),
        tuple(closing),
        tuple(press),
        rot.tobytes(),
        target.tobytes(),
        approach.tobytes(),
        return_contact_pose,
    )
    if key in obj.checks:
        return deepcopy(obj.checks[key])
    names, bounds, pts = _bodies(hand, tuple(opening))
    aligned = pts @ rot.T + target
    # 薄壁和薄片需要比旧的固定 16 个位置更密的路径检查。
    count = max(kin.DESCEND_SAMPLES, 1 + int(np.ceil(np.linalg.norm(approach) / 0.003)))
    path = np.zeros(len(names), bool)
    gap_obj = gap_env = np.inf
    for s in np.linspace(1.0, 0.0, count):
        p = aligned + s * approach
        gaps = np.minimum.reduceat(obj.sdf(p), bounds[:-1])
        hit = gaps <= kin.TOUCH_TOL_M
        path |= hit
        gap_obj = min(gap_obj, float(gaps.min()))
        gap_env = min(gap_env, float(obj.env.gap(p).min()))
    early = [name for name, ok in zip(names, hit) if ok]
    q = opening.copy()
    cols = {f: list(kin.L.FINGER_HAND_COLS[f]) for f in press}
    driven = {i for c in cols.values() for i in c}
    for i, name in enumerate(kin.L.HAND_JOINTS):
        if i not in driven and not (name in kin.FLEX and closing[i] - opening[i] > kin.AUX_MIN_RAD):
            q[i] = closing[i]
    tips = {kin.DISTAL[f]: f for f in press}
    step = kin.CLOSE_SPEED_RAD_S / kin.CONTROL_HZ * kin.TICK_STRIDE
    touch, other = {}, {}
    close_gap = np.inf
    ticks = kin.close_ticks(plan["finger_set"], opening)
    for tick in range(0, ticks + 1, kin.TICK_STRIDE):
        if tick:
            for f, c in cols.items():
                if f not in touch:
                    q[c] += np.clip(closing[c] - q[c], -step, step)
        names, bounds, pts = _bodies(hand, tuple(q))
        p = pts @ rot.T + target
        d = obj.sdf(p)
        close_gap = min(close_gap, float(obj.env.gap(p).min()))
        for i in np.flatnonzero(np.minimum.reduceat(d, bounds[:-1]) <= kin.TOUCH_TOL_M):
            name = names[i]
            f = tips.get(name)
            if f is not None and f not in touch:
                sl = slice(bounds[i], bounds[i + 1])
                finger = p[sl]
                point = finger[d[sl] <= kin.TOUCH_TOL_M].mean(0)
                inward = -obj.normal(point, finger.mean(0))
                touch[f] = dict(
                    tick=tick, point=point.round(4).tolist(), normal_in=inward.round(3).tolist()
                )
            elif f is None and len(touch) < len(press):
                other.setdefault(name, tick)
        if len(touch) == len(press):
            break
    missing = [f for f in press if f not in touch]
    table = gap_env < -kin.TABLE_TOL_M
    result = dict(
        predicted="table" if table else "pre_touch" if early else "never_touched" if missing else "ok",
        pre_touch_bodies=early,
        descend_touch_bodies=sorted(b for b, h in zip(names, path) if h),
        gap_object_m=round(gap_obj, 4),
        gap_table_m=round(gap_env, 4),
        gap_closing_m=round(close_gap, 4),
        touch=touch,
        never_touched=missing,
        other_bodies_first=other,
        table_while_closing=close_gap < -kin.TABLE_TOL_M,
    )
    if return_contact_pose:
        result["contact_pose"] = q.copy() if not missing else None
    if len(touch) >= 2 and "thumb" in touch:
        thumb = np.asarray(touch["thumb"]["normal_in"])
        result["opposition"] = round(
            float(np.mean([-thumb @ t["normal_in"] for f, t in touch.items() if f != "thumb"])), 3
        )
        c = np.mean([t["point"] for t in touch.values()], 0)
        result["contact_offset_m"] = round(float(np.linalg.norm((c - obj.center)[:2])), 4)
        result["contact_height_m"] = round(float(c[2] - obj.table_z), 4)
        if not missing:
            result["quality"] = kin.quality(touch, obj)
    obj.checks[key] = deepcopy(result)
    return result


@contextmanager
def installed():
    global _last
    # 必须先安装，再让策略模块导入接口。力学评分使用预测接触的局部法向。
    with patch.multiple(kin, check=check, ObjectHull=surface), patch.object(
        grasp_need, "centroid", centroid
    ):
        try:
            yield
        finally:
            _last = None
