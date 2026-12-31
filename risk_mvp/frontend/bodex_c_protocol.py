"""UltraDexGrasp 单右手协议。坐标为米、弧度，四元数 wxyz。"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ULTRA = "e0f9784a9bf3030995b635c21ef8621ca3477ea8"
ASSETS = "asset/ur5e_with_xhand_urdf_offset_sim2real"
FILES = {
    "bodex_util.py": "59992a2f3c6f1e1c7e1188d12983c9d03d1fefeeeb37fb386a5a91784bbfcecd",
    "ur5e_with_base_right.urdf": "3deb01ba47311f9f6d63c458c80326d23d486fce387ae64326b9e5caa86ac5f1",
    "ur5e_with_xhand_right_limited_joint.urdf": "bf228b60cf3d8a406a075a379dcf7332b9f6a1e4a9de9ef77a875ece24adc3ab",
    "ur5e_with_base_right.yaml": "36db4393c0b5c6d2e376de8e5e0125b03b7e7c34304ecff39d75a2cbc043d08b",
    "ur5e_with_xhand_right.yaml": "e526dd38fb1ca3466e8b0c17fe92ce3e161725e5bdc4a3f444dd2ee23ce619de",
    "ur5e_with_xhand_right_without_lock.yaml": "70e82e7c6ae28ccad5038f945ce34e3d855872548d9c1f68af093494527902c3",
}
HAND = 4  # rollout.sh 的 right three-finger tripod，三个物体使用同一模式
COUNT = 100
HOME = np.deg2rad([20, 20, 20, 5, 20, 20, 20, 20, 20, 20, 20, 20])
DIRECTION = np.array([0.25, -0.25, -1.0])
DIRECTION /= np.linalg.norm(DIRECTION)


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)

    def get(name):
        path = folder / name
        if not path.exists():
            rel = "util" if name.endswith(".py") else ASSETS
            url = f"https://raw.githubusercontent.com/Sage-PhysicalAI/UltraDexGrasp/{ULTRA}/{rel}/{name}"
            body = subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
            if sha256(body).hexdigest() != FILES[name]:
                raise ValueError(f"上游文件校验失败 {name}")
            path.write_bytes(body)
        if sha256(path.read_bytes()).hexdigest() != FILES[name]:
            raise ValueError(f"上游副本已变化 {name}")

    with ThreadPoolExecutor(len(FILES)) as pool:
        list(pool.map(get, FILES))


def matrix(pose):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]]).as_matrix()
    t[:3, 3] = pose[:3]
    return t


def pose(t):
    return np.r_[t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_quat()[[3, 0, 1, 2]]]


def origin(joint):
    node = joint.find("origin")
    t = np.eye(4)
    t[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
    t[:3, :3] = Rotation.from_euler("xyz", np.fromstring(node.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return t


def set_origin(joint, t):
    node = joint.find("origin")
    node.set("xyz", " ".join(map(str, t[:3, 3])))
    node.set("rpy", " ".join(map(str, Rotation.from_matrix(t[:3, :3]).as_euler("xyz"))))


def prepare_arm(upstream, folder, local, hand, axes, arm_names):
    """保留官方机械臂配置的关节轴和碰撞球。按本机法兰和安装基座校正固定变换。"""

    def joint(tree, name):
        return tree.find(f"joint[@name='{name}']")

    robot = ET.parse(local)
    base_to_wrist = origin(joint(ET.parse(hand), "base_joint"))
    base_to_wrist[:3, :3] = base_to_wrist[:3, :3] @ axes.T
    mount = np.eye(4)
    for name in ("wrist_3-flange", "flange-tool0", "tool02Flange_fixed_joint", "Flange2hand_fixed_joint"):
        mount = mount @ origin(joint(robot, name))
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted(upstream.glob("*.urdf")):
        tree = ET.parse(path)
        for name in arm_names:
            a, b = joint(robot, name), joint(tree, name)
            np.testing.assert_allclose(origin(a), origin(b), atol=1e-6)
            np.testing.assert_allclose(
                np.fromstring(a.find("axis").get("xyz"), sep=" "),
                np.fromstring(b.find("axis").get("xyz"), sep=" "),
                atol=1e-6,
            )
            # 上游 UR5e 的工位角度窗口排除了本机 UR7e 的初始姿态。
            # 仅同步机械臂的实际位置上下限，保留其余规划配置。
            for key in ("lower", "upper"):
                b.find("limit").set(key, a.find("limit").attrib[key])
        name = "base_link-base_link_inertia"
        set_origin(joint(tree, name), origin(joint(robot, name)))
        set_origin(joint(tree, "arm_hand_joint"), mount @ np.linalg.inv(base_to_wrist))
        # cuRobo 的机械臂碰撞由 YAML 球体定义。这里无需加载渲染资源。
        for link in tree.findall("link"):
            for tag in ("visual", "collision"):
                for node in link.findall(tag):
                    link.remove(node)
        tree.write(folder / path.name)
    return base_to_wrist


def pregrasp(candidates):
    """在 BODex 虚拟 base 坐标定义进手方向，不能换到 Genesis 手腕坐标后再偏移。"""
    q = candidates.copy()
    if len(q):
        rot = Rotation.from_quat(q[:, 1, [4, 5, 6, 3]])
        q[:, 0, :3] = q[:, 1, :3] - 0.1 * rot.apply(DIRECTION)
        q[:, 0, 3:7] = q[:, 1, 3:7]
    return q


def distance(initial, grasps):
    relative = Rotation.from_quat(initial[[4, 5, 6, 3]]).inv() * Rotation.from_quat(grasps[:, [4, 5, 6, 3]])
    return np.linalg.norm(grasps[:, :3] - initial[:3], axis=1) + relative.magnitude()


def keyframes(candidate):
    """rollout.py 先生成收紧目标，选定后才替换前两个阶段的手指目标。"""
    keys = candidate.copy()
    pre, grasp = keys[0, 7:].copy(), keys[1, 7:]
    opened = np.where(np.abs(HOME) < np.abs(grasp), HOME, grasp)
    keys[1, 7:] = pre
    keys[0, 7:] = pre - (pre - opened) * 2 / 3
    return keys


def trim(traj, positions, quats):
    """与官方相同，压缩相邻的停顿帧，跳过当前起始点。"""
    q = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    cos = np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0.0, 1.0)
    delta = np.linalg.norm(np.diff(positions, axis=0), axis=1) + np.arccos(cos)
    avg = delta.sum() / (len(traj) * 0.9)
    i = len(delta) - 1
    while i >= 1:
        if delta[i] + delta[i - 1] < avg:
            traj = np.delete(traj, i, axis=0)
            delta[i - 1] += delta[i]
            delta = np.delete(delta, i)
        i -= 1
    return traj[1:]


def targets(stage, arm, q_hand, keys):
    hand = (
        np.broadcast_to(keys[2, 7:], (len(arm), 12))
        if stage == 3
        else np.linspace(q_hand, keys[stage, 7:], len(arm) + 1)[1:]
    )
    return np.column_stack([arm, hand])
