"""BODex 选姿。只看观测、固定障碍和机械臂可达性，不推进仿真。"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from risk_mvp import egg_stand, scene
from risk_mvp.frontend import api, kin

LIFT = np.array([0.0, 0.0, 0.05])
# 与 Genesis 单腕逆解的默认位置、转角容差一致。
IK_POS_M, IK_ROT_RAD = 5e-4, 5e-3


@lru_cache(maxsize=1)
def mount_points(urdf=Path("ur7e_xhand_sim/generated/ur7e_xhand.urdf")):
    """腕部相机、法兰和末端腕节随手腕刚性运动。用仿真实际加载的碰撞形状。"""
    model = ET.parse(urdf)
    joints = {j.find("child").get("link"): j for j in model.findall("joint")}

    def origin(node):
        t = node.find("origin")
        xyz = np.fromstring(t.get("xyz"), sep=" ")
        return kin.tf(kin.rpy_mat(*np.fromstring(t.get("rpy"), sep=" ")), xyz)

    # 从手腕逆推固定关节，所有点都换到 right_hand_link 的坐标系。
    frames = {kin.ROOT_LINK: np.eye(4)}
    link = kin.ROOT_LINK
    while joints[link].get("type") == "fixed":
        joint = joints[link]
        parent = joint.find("parent").get("link")
        frames[parent] = frames[link] @ np.linalg.inv(origin(joint))
        link = parent
    frames["camera_link"] = frames["Flange_base_link"] @ origin(joints["camera_link"])
    points = []
    for link in ("camera_link", "Flange_base_link", "wrist_3_link"):
        for collision in model.findall(f"link[@name='{link}']/collision"):
            box = collision.find("geometry/box")
            if box is not None:
                part = trimesh.creation.box(extents=np.fromstring(box.get("size"), sep=" "))
            else:
                part = trimesh.load(collision.find("geometry/mesh").get("filename"), force="mesh")
            part.apply_transform(frames[link] @ origin(collision))
            n = int(part.area / kin.POINT_SPACING_M**2)
            points.extend([part.vertices, trimesh.sample.sample_surface(part, n, seed=0)[0]])
    return np.vstack(points)


def hand_points(center, pose):
    hand = kin.model().body_points(pose[7:])
    points = np.vstack([*hand.values(), mount_points()])
    return points @ kin.quat_mat(pose[3:7]).T + center + pose[:3]


class Workspace:
    """支座固定在桌面，不能跟随物体的摆放偏移，也不能把整个桌面抬高。"""

    def __init__(self, sc):
        self.posts = (sc.info.get("stand") or {}).get("posts", ())
        self.fixture = None
        if hasattr(sc, "fixture"):
            base, _ = egg_stand.poses((*scene.OBJECT_XY, scene.TABLE_TOP_Z))
            mesh = trimesh.load(egg_stand.BASE, force="mesh", process=False)
            mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            mesh.apply_translation(base["pos"])
            # 保留蛋托凹口，不能用凸包填满。
            self.fixture = mesh.voxelized(pitch=kin.TOUCH_TOL_M).fill()

    def blocked(self, points):
        z = points[:, 2] - scene.TABLE_TOP_Z
        if z.min() < kin.TABLE_TOL_M:
            return "table"
        for dx, dy, h, r in self.posts:
            xy = points[:, :2] - scene.OBJECT_XY - [dx, dy]
            if np.any((z < h + kin.TABLE_TOL_M) & (np.abs(xy).max(1) < r + kin.TABLE_TOL_M)):
                return "support"
        if self.fixture is not None and self.fixture.is_filled(points).any():
            return "support"
        return None


def clear_plans(obs, ranked, workspace, rejected):
    # 把物体凸包沿下降方向扫过 12 cm，一次检查名义竖直下降段是否提前触物。
    center = np.asarray(obs["center"])
    pts = np.asarray(obs["points"])
    swept = kin.ObjectHull(dict(center=center, points=np.vstack([pts, pts - api.APPROACH_DEFAULT])))
    lo = swept.points.min(0) - kin.TOUCH_TOL_M
    hi = swept.points.max(0) + kin.TOUCH_TOL_M
    for plan in ranked:
        pre = hand_points(center, np.asarray(plan["pre"]))
        reason = workspace.blocked(pre)
        if not reason:
            near = pre[((pre >= lo) & (pre <= hi)).all(1)]
            if len(near) and np.any(swept.sdf(near) <= kin.TOUCH_TOL_M):
                reason = "pre_touch"
        if not reason:
            # 合拢时允许接触物体。收紧指令是施力目标，不要求手指穿过物体到位。
            reason = workspace.blocked(hand_points(center, np.asarray(plan["grasp"])))
        if reason:
            rejected[reason] += 1
        else:
            yield plan


def choose(sc, observations, rankings):
    """每个环境一次只查当前最高分候选。找到了就停止，没有可执行解则保留空行。"""
    workspace = Workspace(sc)
    rejected = [Counter() for _ in observations]
    options = [
        clear_plans(obs, ranked, workspace, counts)
        for obs, ranked, counts in zip(observations, rankings, rejected, strict=True)
    ]
    centers = np.stack([o["center"] for o in observations])
    selected = [None] * len(options)
    while True:
        batch = [next(it, None) if p is None else None for it, p in zip(options, selected, strict=True)]
        live = np.array([p is not None for p in batch])
        if not live.any():
            break
        # sc.ik 要求批大小与场景一致。空行用真实目标填充，不参与选择。
        for name, offset, phase in (
            ("pre", api.APPROACH_DEFAULT, "approach"),
            ("pre", 0.0, "pre"),
            ("grasp", 0.0, "grasp"),
            ("grasp", LIFT, "lift"),
        ):
            first = np.flatnonzero(live)[0]
            wrist = np.stack([(p or batch[first])[name][:7] for p in batch])
            target = centers + wrist[:, :3] + offset
            target[~live] = target[first]
            wrist[~live] = wrist[first]
            q, error = sc.ik(target, wrist[:, 3:7])
            reachable = (
                np.isfinite(q).all(1)
                & (np.linalg.norm(error[:, :3], axis=1) <= IK_POS_M)
                & (np.linalg.norm(error[:, 3:], axis=1) <= IK_ROT_RAD)
            )
            for i in np.flatnonzero(live & ~reachable):
                rejected[i]["ik_" + phase] += 1
            live &= reachable
            if not live.any():
                break
        for i in np.flatnonzero(live):
            selected[i] = batch[i]
    return selected, rejected
