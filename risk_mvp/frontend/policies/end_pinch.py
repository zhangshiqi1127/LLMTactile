"""用点云长轴规划凸出支座的薄片，其他形状沿用已冻结的候选。"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from risk_mvp.frontend import api, grasp_need, kin


def footprint(obs):
    # 最小面积外接矩形。最长的投影通常是对角线，不能直接当长轴。
    pts = np.asarray(obs["points"])
    angles = np.deg2rad(np.arange(180))
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    width = np.ptp(pts[:, :2] @ axes.T, axis=0)
    i = int(np.argmin(width[:90] * width[90:]))
    if width[i] < width[i + 90]:
        i += 90
    frame = api.yaw_mat(float(i))
    local = pts @ frame
    lo, hi = np.quantile(local, [0.01, 0.99], axis=0)
    return frame, frame @ ((lo + hi) / 2), hi - lo


def finger_pair(hand, length):
    # 同步合拢，找两指末节间隙等于物体长边时的两处最近点。
    q = api.hand_template("pinch")["hand_open"]
    q[6:] = 0
    lo, hi = 0.0, 0.6
    for _ in range(9):
        close = (lo + hi) / 2
        pose = q.copy()
        pose[[1, 2, 4, 5]] += close
        bodies = hand.body_points(pose)
        thumb, index = (bodies[kin.DISTAL[f]] for f in ("thumb", "index"))
        d, j = cKDTree(index).query(thumb)
        i = int(d.argmin())
        if d[i] > length:
            lo = close
        else:
            hi = close
    return thumb[i], index[j[i]], q


def plans(frame, center, length, hand):
    thumb, index, opened = finger_pair(hand, length)
    between = (thumb - index) / np.linalg.norm(thumb - index)
    # 腕部向上，指腹接触点的连线指向物体长轴。
    midpoint = (thumb + index) / 2
    side = np.cross(-midpoint, between)
    side /= np.linalg.norm(side)
    basis = np.column_stack((between, side, np.cross(between, side)))
    for flip in (0, 180):
        for tilt in (0, -25, 25, -45):
            R = frame @ api.yaw_mat(flip) @ api.axis_mat((1, 0, 0), tilt) @ basis.T
            p = api.hand_template("pinch")
            p["hand_open"] = opened.copy()
            p["hand_close"][[0, 3]] = opened[[0, 3]]
            p["hand_close"][6:] = 0
            p.update(
                finger_set="pinch",
                offset=center - R @ midpoint,
                quat=np.roll(Rotation.from_matrix(R).as_quat(), 1),
            )
            yield p


class SupportCheck:
    """复用合拢过程的手部几何点，检查是否进入固定方块。"""

    def __init__(self, hand, plan, obs, origin, size):
        self.hand = hand
        self.R = kin.quat_mat(plan["quat"])
        self.offset = obs["center"] + plan["offset"] - origin
        self.half = size / 2
        self.blocked = False

    def body_points(self, q):
        bodies = self.hand.body_points(q)
        if not self.blocked:
            points = np.concatenate(list(bodies.values())) @ self.R.T + self.offset
            # 垂直下降时，目标高度是最接近方块的位置。
            self.blocked = bool(np.any(np.max(np.abs(points), axis=1) <= self.half))
        return bodies


def candidates(obs, base, table_z, support_xy, size):
    frame, center, (length, width, thickness) = footprint(obs)
    height = obs["center"][2] + center[2] - table_z
    if not (
        size < length < 0.12
        and length > 1.15 * width
        and thickness < 0.5 * width
        and abs(height - thickness / 2 - size) < 0.01
    ):
        return base.candidates(obs)
    hand = kin.model()
    origin = np.array([*support_xy, table_z + size / 2])
    options = []
    for plan in plans(frame, center, length, hand):
        probe = SupportCheck(hand, plan, obs, origin, size)
        r = kin.check(obs, plan, hand=probe, table_z=table_z)
        points = [np.asarray(c["point"]) - obs["center"] - center for c in r["touch"].values()]
        ends = sorted(v @ frame[:, 0] for v in points)
        ok = (
            r["predicted"] == "ok" and len(ends) == 2 and ends[0] < -0.4 * length and ends[1] > 0.4 * length
        )
        blocked = probe.blocked or r["table_while_closing"] or r["predicted"] == "table"
        need = grasp_need.plan_need(obs, plan, r) if ok and not blocked else np.inf
        options.append((blocked, not ok, plan, need))
    # 当静力模型不给出有限解时，优先选择不碰支座、两端都接触的姿势。
    options.sort(key=lambda item: item[:2])
    return [(plan, need) for _, _, plan, need in options]


class EndPinchPolicy:
    def __init__(self, base, table_z, support_xy, size):
        self.base = base
        self.table_z = table_z
        self.support_xy = support_xy
        self.size = size

    def candidates(self, obs):
        return candidates(obs, self.base, self.table_z, self.support_xy, self.size)

    def plan(self, obs):
        return min(self.candidates(obs), key=lambda v: v[1])[0]

    def retry(self, obs, report):
        return None
