"""hundred-F 的表面与环境观测。世界坐标为米，物体点相对测得的中心。"""
from hashlib import sha256
from itertools import product

import numpy as np

from risk_mvp import scene
from risk_mvp.frontend import harness as H
from ur7e_xhand_sim.platform_asset import TABLETOP_XY_M

OBJECT_POINTS = 8192
ENV_POINTS = 32768


def sample_surface(mesh):
    """对原始三角面按面积分层抽样。保留内壁，不更改已居中的网格。"""
    rng = np.random.default_rng(62001)
    cumulative = np.cumsum(mesh.area_faces, dtype=np.float64)
    if not len(cumulative) or not 0 < cumulative[-1] < np.inf:
        raise ValueError("物体没有可采样的三角面")
    targets = (np.arange(OBJECT_POINTS) + rng.random(OBJECT_POINTS)) * (cumulative[-1] / OBJECT_POINTS)
    indices = np.searchsorted(cumulative, targets, side="right")
    a, b, c = np.asarray(mesh.triangles)[indices].transpose(1, 0, 2)
    u = np.sqrt(rng.random((OBJECT_POINTS, 1)))
    v = rng.random((OBJECT_POINTS, 1))
    return (1 - u) * a + u * ((1 - v) * b + v * c)


def _support_points(rng, lo, hi):
    # 保留四个顶角，使稀疏观测也能确定凸台的真实边界。底面紧贴桌面，不采样。
    corners = np.array(list(product((lo[0], hi[0]), (lo[1], hi[1]), (hi[2],))))
    p = rng.uniform(lo, hi, size=(4096 - len(corners), 3))
    for i, (axis, value) in enumerate(((0, lo[0]), (0, hi[0]), (1, lo[1]), (1, hi[1]), (2, hi[2]))):
        p[i::5, axis] = value
    return np.vstack((corners, p))


def environment(info):
    """固定桌面和方块，与物体的随机偏移、旋转及测量噪声无关。"""
    rng = np.random.default_rng(62002)
    z = scene.TABLE_TOP_Z
    stand = info.get("stand") or {}
    if stand and not stand.get("box"):
        raise ValueError("当前训练场景只支持方块支座")
    boxes, supports = [], []
    for dx, dy, h, radius in stand.get("posts", ()):
        x, y = scene.OBJECT_XY[0] + dx, scene.OBJECT_XY[1] + dy
        lo, hi = (x - radius, y - radius, z), (x + radius, y + radius, z + h)
        boxes.append((lo, hi))
        supports.append(_support_points(rng, lo, hi))

    low, high = np.asarray(TABLETOP_XY_M).T
    xy = [np.array(list(product(*TABLETOP_XY_M)))]
    remaining = ENV_POINTS - len(xy[0]) - sum(len(p) for p in supports)
    while remaining:
        points = rng.uniform(low, high, size=(remaining, 2))
        for lo, hi in boxes:
            points = points[~np.all((points >= lo[:2]) & (points <= hi[:2]), axis=1)]
        xy.append(points)
        remaining -= len(points)
    table = np.vstack(xy)
    return np.vstack([np.column_stack((table, np.full(len(table), z))), *supports])


def observations(oid, lays, seed, local_points, env_points, centers):
    """保留原中心和点噪声标准差。与手腕执行共用同一批测量，不经 256 点截断。"""
    observations = []
    for layout, center in zip(lays, centers, strict=True):
        rng = H.rng_for(seed, oid, layout["layout"], "obs", 0)
        measured = np.asarray(center, float) + rng.normal(0, H.api.CENTER_NOISE_M)
        points = H.L.world_verts(local_points, layout["yaw_deg"]) + (center - measured)
        points += rng.normal(0, H.api.POINT_NOISE_M, points.shape)
        observations.append(
            dict(
                center=measured,
                points=points,
                height=float(np.ptp(points[:, 2])),
                attempt=0,
                env_points=env_points,
            )
        )
    return observations


def digest_observations(obslist):
    """对原始数值字节做摘要，环境点云在每批内共享，只计入一次。"""
    digest = sha256()

    def update(value):
        a = np.ascontiguousarray(value)
        digest.update(f"{a.dtype.str}:{a.shape}:".encode("ascii"))
        digest.update(a)

    env = obslist[0]["env_points"]
    update(env)
    for obs in obslist:
        other = obs["env_points"]
        if other is not env and not np.array_equal(other, env):
            raise ValueError("同批环境点云不一致")
        for key in ("center", "points", "height", "attempt"):
            update(obs[key])
    return digest.hexdigest()
