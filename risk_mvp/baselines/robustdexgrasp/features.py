"""根据上游环境和训练脚本分别计算教师、学生输入和奖励。"""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from risk_mvp import scene
from .env import TIPS

PROPRIO, CONTACT, GEOMETRY = 36, 26, 18 * 3
WIDTH = PROPRIO + CONTACT + 18 + 6 + 9 + GEOMETRY
TIP_LOCAL = np.array([[0, 0.05022765, 0]] + [[0, 0, 0.042248]] * 4)


def nearest(joints, points):
    index = torch.cdist(joints, points).argmin(2)
    return points.gather(1, index[..., None].expand(-1, -1, 3)) - joints


def contacts(env):
    sc = env.sc
    c = sc.robot.get_contacts(is_padded=True)
    a, b, mask, force = (scene.cpu(c[k]) for k in ("link_a", "link_b", "valid_mask", "force_a"))
    masks = mask.astype(bool)
    arm_start, arm_end = sc.robot_links
    self_contact = masks & (a >= arm_start) & (a < arm_end) & (b >= arm_start) & (b < arm_end)
    slot = np.zeros(arm_end + 1, int)
    slot[env.hand + env.arm] = np.arange(1, 20)
    impulses = np.zeros((2, sc.E, 20, 3))
    for left, right, sign in [(a, b, 1.0), (b, a, -1.0)]:
        table = (right >= sc.table_links[0]) & (right < sc.table_links[1])
        for post in getattr(sc, "stand", ()):
            table |= (right >= post.link_start) & (right < post.link_end)
        e, k = np.nonzero(
            masks & (left >= arm_start) & (left < arm_end) & (table | (right == sc.obj_link))
        )
        np.add.at(impulses, (table[e, k].astype(int), e, slot[left[e, k]]), sign * 0.01 * force[e, k])
    return impulses[0, :, 1:14], impulses[1, :, 1:14], impulses[1, :, 14:], self_contact.sum(1)


def weights():
    distance = np.ones(18)
    distance[0], distance[-5:], distance[-5] = 0, 4, 8
    contact = np.ones(13)
    contact[0] = 0
    contact[TIPS] *= 3
    contact[1:4] *= 2
    contact[3] *= 2
    return distance * 16 / distance.sum(), contact * 13 / contact.sum()


def cost_height(h):
    return -np.log(50 * np.clip(h, 0.002, 0.02))


def norm2(x):
    return (x * x).sum(-1)


def reward(distance, h, arm_h, impulses, velocity, displacement):
    obj, table, arm, collision = impulses
    wrist_v, wrist_w, obj_v, obj_w, arm_v = velocity
    dw, cw = weights()
    cap = np.full(13, 0.1)
    cap[1:4] = 0.2
    horizontal = np.linalg.norm(obj[:, :, :2], axis=2)
    ti = np.linalg.norm(table, axis=2)
    ai = np.linalg.norm(arm, axis=2)
    return (
        -0.5 * (distance @ dw)
        + 1.5 * ((norm2(obj) > 0) @ cw) / 13
        + np.minimum(horizontal, cap) @ cw
        - 0.03 * (cost_height(h) @ dw)
        - ((ti > 0) @ cw) / 13
        - 0.5 * (np.minimum(ti, cap) @ cw)
        - 0.05 * cost_height(arm_h[:, 2:]).sum(1)
        - 0.1 * np.sqrt((ai > 0).sum(1))
        - 0.1 * np.linalg.norm(ai, axis=1)
        - collision
        - 5 * np.linalg.norm(displacement, axis=1)
        - norm2(wrist_v) * np.where(norm2(wrist_v) > 0.25**2, 10.0, 1.0)
        - 0.1 * norm2(wrist_w)
        - 15 * norm2(obj_v)
        - 0.2 * norm2(obj_w)
        - norm2(np.where(abs(arm_v) > 0.5, 4 * arm_v, arm_v))
    )


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def rotation(q):
    return Rotation.from_quat(q[:, [1, 2, 3, 0]])


class Features:
    def __init__(self, env):
        self.env = env
        self.student_points = tensor(env.points)
        if not env.test:
            # 例行训练采样完整表面，学生看不到这些点或实时位姿。
            self.full = tensor(
                np.repeat([env.info[o]["mesh"].sample(512) for o in env.ids], env.count, 0)
            )
        self.start = rotation(env.initial_quat)

    def read(self):
        e = self.env
        sc, cpu = e.sc, scene.cpu
        q = sc.q()
        proprio = np.c_[q, sc.target - q]
        links = cpu(sc.robot.get_links_pos())[:, np.array(e.hand + e.arm) - sc.robot.link_start]
        orient = cpu(sc.robot.get_links_quat())[:, np.array(e.hand) - sc.robot.link_start]
        wr = rotation(orient[:, 0])
        tips = links[:, TIPS] + np.einsum("nfij,fj->nfi", scene.quat_to_mat(orient[:, TIPS]), TIP_LOCAL)
        points = np.concatenate([links[:, :13], tips], axis=1)
        h, arm_h = points[:, :, 2] - scene.TABLE_TOP_Z, links[:, 13:, 2] - scene.TABLE_TOP_Z
        pose = np.c_[links[:, 0], (self.start.inv() * wr).as_rotvec(), wr.as_rotvec()]
        student_p = proprio.copy()
        observed = points
        if e.student:
            noise = e.rng.uniform(-1, 1, q.shape) * np.repeat([0.005, 0.02], [6, 12])
            student_p += np.c_[noise, -noise]
            observed = points + e.rng.uniform(-0.01, 0.01, points.shape)
        public = torch.cat(
            (
                tensor(student_p),
                tensor(np.c_[h, arm_h, pose]),
                nearest(tensor(observed), self.student_points).flatten(1),
            ),
            1,
        )
        if e.test:
            return public, None, None
        rot = scene.quat_to_mat(cpu(sc.obj.get_quat()))
        center = cpu(sc.obj.get_pos()) - np.einsum("nij,nj->ni", rot, e.offset)
        world = self.full @ tensor(rot).transpose(1, 2) + tensor(center)[:, None]
        vec = nearest(tensor(points), world)
        imp = contacts(e)
        values = np.linalg.norm(imp[0], axis=2)
        expert = torch.cat(
            (tensor(np.c_[proprio, values > 0, values, h, arm_h, pose]), vec.flatten(1)), 1
        )
        velocities = (
            cpu(sc.wrist.get_vel()),
            cpu(sc.wrist.get_ang()),
            cpu(sc.obj.get_vel()),
            cpu(sc.obj.get_ang()),
            cpu(sc.robot.get_dofs_velocity(sc.arm_idx)),
        )
        r = reward(cpu(vec.norm(dim=-1)), h, arm_h, imp, velocities, center - e.center)
        return public, expert, tensor(r)
