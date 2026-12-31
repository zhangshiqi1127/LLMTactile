"""把 Genesis 实际装配的 D405 和分件法兰转换到 UltraDexGrasp 的虚拟 base 坐标。"""
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
import trimesh

if __package__:
    from . import bodex_c_protocol as P
else:
    import bodex_c_protocol as P


def assembly(urdf, base_to_wrist):
    robot = ET.parse(urdf)
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    palm, camera = joints["right_hand_link"], joints["camera_link"]
    for joint in (palm, camera):
        if joint.get("type") != "fixed" or joint.find("parent").get("link") != "Flange_base_link":
            raise ValueError("相机或手腕安装关系已变")
    flange = np.asarray(base_to_wrist) @ np.linalg.inv(P.origin(palm))
    parts = {}
    for name, frame in [("camera_link", flange @ P.origin(camera)), ("Flange_base_link", flange)]:
        nodes = robot.findall(f"link[@name='{name}']/collision")
        if len(nodes) != (1 if name == "camera_link" else 3):
            raise ValueError("需要相机碰撞盒和 Genesis 生成的三个法兰凸件")
        for i, node in enumerate(nodes):
            if name == "camera_link":
                size = np.fromstring(node.find("geometry/box").get("size"), sep=" ")
                mesh = trimesh.creation.box(extents=size)
                label = "D405"
            else:
                spec = node.find("geometry/mesh")
                path = Path(urdf).parent / spec.get("filename")
                mesh = trimesh.load(path, force="mesh", process=False)
                mesh.apply_scale(np.fromstring(spec.get("scale", "1 1 1"), sep=" "))
                label = f"flange_{i}"
            mesh.apply_transform(frame @ P.origin(node))
            parts[label] = np.asarray(mesh.convex_hull.vertices).tolist()
    return parts


def inscribed(parts):
    """cuRobo 使用球体。只放入各凸件内部，不跨过法兰空隙，不外扩边界。"""
    balls = []
    for vertices in parts.values():
        v = np.asarray(vertices)
        planes = ConvexHull(v).equations
        # 包围盒内的均匀格心和几何中心，半径由最近支撑面决定。
        grid = np.asarray(list(product((1 / 6, 1 / 2, 5 / 6), repeat=3)))
        pts = v.min(0) + grid * np.ptp(v, axis=0)
        for center in np.vstack([pts, v.mean(0)]):
            radius = -float((planes[:, :3] @ center + planes[:, 3]).max())
            if radius > 0:
                balls.append(dict(center=center.tolist(), radius=radius))
    return balls


def attach(robot, balls):
    kin = robot["kinematics"]
    link = kin["ee_link"]
    if link != "base" or link in kin["collision_link_names"]:
        raise ValueError("规划器 base 碰撞配置已变")
    kin["collision_link_names"].append(link)
    kin["collision_spheres"][link] = balls
    # 只排除同一刚体上的固定连接面，保留已有的全部碰撞对。
    kin["self_collision_ignore"][link] = ["wrist_3_link", "right_hand_link"]
    kin["self_collision_buffer"][link] = 0.0
    return robot


class Mount:
    """实体几何终检。三件物体均按 Genesis 单凸包，使用 C 的规划桌面。"""

    def __init__(self, parts, height):
        self.parts = {k: np.asarray(v) for k, v in parts.items()}
        self.planes = {k: ConvexHull(v).equations for k, v in self.parts.items()}
        self.height = height
        self.object = None

    def set_object(self, vertices, pose):
        world = P.matrix(pose)
        self.object = ConvexHull(vertices @ world[:3, :3].T + world[:3, 3])
        self.low = self.object.points.min(0)
        self.high = self.object.points.max(0)

    def gap(self, frame):
        return {
            name: float((v @ frame[2, :3]).min() + frame[2, 3] - self.height)
            for name, v in self.parts.items()
        }

    def blocked(self, frame, *, check_object=True):
        # 高度在每个凸件的顶点处取最小值。物体相交用两个凸体的半空间可行性判定。
        for name, d in self.gap(frame).items():
            if d < 0:
                return name + "_table"
        if check_object and self.object is not None:
            for name, v in self.parts.items():
                xyz = v @ frame[:3, :3].T + frame[:3, 3]
                if np.any(xyz.min(0) > self.high) or np.any(xyz.max(0) < self.low):
                    continue
                p = self.planes[name]
                a = p[:, :3] @ frame[:3, :3].T
                b = a @ frame[:3, 3] - p[:, 3]
                geom = self.object.equations
                result = linprog(
                    np.zeros(3),
                    np.vstack([a, geom[:, :3]]),
                    np.r_[b, -geom[:, 3]],
                    bounds=(None, None),
                    method="highs",
                )
                if result.success:
                    return name + "_object"
                if result.status != 2:
                    raise ValueError(result.message)
        return None
