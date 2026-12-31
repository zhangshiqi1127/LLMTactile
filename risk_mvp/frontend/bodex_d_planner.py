"""复用 C 的规划器，只扩展两个固定部件的碰撞几何。"""
from collections import Counter
import hashlib
import json
from unittest.mock import patch

import numpy as np
import trimesh

if __package__:
    from . import bodex_c_planner as C, bodex_d_mount as M
else:
    import bodex_c_planner as C
    import bodex_d_mount as M


def cached_only(root):
    # 不创建生成器。缺候选时在进入 C 的 select 之前退出。
    import subprocess
    from bodex.util_file import get_content_path

    revision = subprocess.check_output(
        ["git", "-C", get_content_path(), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != json.loads((root / "protocol.json").read_text())["solver"]:
        raise ValueError("BODex_api 版本不匹配")
    return None


class Planner(C.Planner):
    def __init__(self, folder):
        self.protocol = json.loads((folder.parent / "mount.json").read_text())
        self.mount = M.Mount(self.protocol["parts"], self.protocol["height"])
        self.mesh = np.asarray(
            trimesh.load(folder / "mesh/simplified.obj", force="mesh", process=False).vertices
        )
        with patch.object(C, "generator", cached_only):
            super().__init__(folder)

    def robot(self, name, fingers=None):
        # 与 C 一样，初始机械臂 IK 不接入环境。世界碰撞和运动规划共用同一套安装件。
        if name == "base_right":
            return super().robot(name, fingers)
        original = C.config

        def config(*a, **kw):
            return M.attach(original(*a, **kw), self.protocol["balls"])

        with patch.object(C, "config", config):
            return super().robot(name, fingers)

    def select(self, layout, object_pose, ee, q):
        source = self.folder / str(layout) / "candidates.npz"
        if (
            hashlib.sha256(source.read_bytes()).hexdigest()
            != self.protocol["caches"][self.folder.name][str(layout)]
        ):
            raise ValueError("候选与 C 不符，禁止重新求解")
        self.mount.set_object(self.mesh, object_pose)
        self.excluded = Counter()
        result = super().select(layout, object_pose, ee, q)
        result["stats"]["mount_rejections"] = dict(self.excluded)
        if self.keys is not None:
            result["mount_gap_m"] = [self.mount.gap(M.P.matrix(key)) for key in self.keys]
        return result

    def inverse(self, poses):
        # C 在预抓位和抓取位分别调用该接口。只排除安装件碰撞，不改手指判据或候选分数。
        ok, arms = super().inverse(poses)
        keep = []
        for row, i in enumerate(np.flatnonzero(ok)):
            obstruction = self.mount.blocked(M.P.matrix(poses[i]))
            if obstruction is None:
                keep.append(row)
            else:
                self.excluded[obstruction] += 1
                ok[i] = False
        return ok, arms[keep]

    def motion(self, stage, q, ee):
        reply = super().motion(stage, q, ee)
        if "failure" in reply:
            return reply
        # C 的进手阶段清空环境以允许指腹接触。单独核对安装件，不改变整手的世界碰撞设置。
        import torch

        targets = np.asarray(reply["targets"])[:, :6]
        state = self.ik.kinematics.get_state(
            torch.as_tensor(targets.copy(), device="cuda", dtype=torch.float32)
        )
        xyz = state.ee_position.cpu().numpy()
        quat = state.ee_quaternion.cpu().numpy()
        for j, p in enumerate(np.column_stack([xyz, quat])):
            # 提起时物体已不是静态障碍物，不拿原位网格阻挡提起。
            obstruction = self.mount.blocked(M.P.matrix(p), check_object=stage != 3)
            if obstruction:
                return dict(failure=f"{obstruction} frame {j}")
        return reply


if __name__ == "__main__":
    with patch.object(C, "Planner", Planner):
        C.main()
