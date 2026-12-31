"""共享评测器，只读物体接触，不改变控制器能看到的触觉。"""

from pathlib import Path

import numpy as np

from risk_mvp import scene
from risk_mvp.frontend import hundred_l as L
from ur7e_xhand_sim.build_assets import FINGERS

ROOT = Path("outputs/risk_mvp/robustdexgrasp")
SEED = 8002
N = 24


def summarize(forces, limits, gap, supported, valid):
    """时间、环境、指端。gap 与 supported 包含提起末和随后 120 帧。"""
    f = np.asarray(forces, float)
    gap, supported = np.asarray(gap), np.asarray(supported, bool)
    n = len(limits)
    if (
        f.ndim != 3
        or f.shape[1:] != (n, 5)
        or len(f) < 241
        or gap.shape != (121, n)
        or supported.shape != gap.shape
        or not np.isfinite(f).all()
        or not np.isfinite(gap).all()
    ):
        raise ValueError("五指或离台记录不完整")
    sustained = np.minimum(np.minimum(f[2:], f[1:-1]), f[:-2]).max(0)
    broke = (sustained > np.asarray(limits)[:, None]).any(1)
    good = (gap > 0) & ~supported & (f[-121:].max(2) > 0.05)
    held = good.all(0) & valid
    return [
        dict(
            layout=i,
            valid=bool(valid[i]),
            held=bool(held[i]),
            damaged=bool(broke[i]),
            safe=bool(held[i] and not broke[i]),
            lost_hold=bool(good[0, i] and not good[:, i].all()),
            threshold_N=float(limits[i]),
            sustained_N=float(sustained[i].max()),
            peak_N=float(f[:, i].max()),
            min_gap_mm=float(gap[:, i].min() * 1000),
            ticks=len(f),
        )
        for i in range(n)
    ]


class Recorder:
    def __init__(self, sc, lays):
        self.sc = sc
        self.limits = [x["threshold_N"] for x in lays]
        self.tips = [sc.robot.get_link(name).idx for name in FINGERS.values()]
        self.vertices = np.asarray(sc.info["mesh"].convex_hull.vertices)
        self.blocks = None
        self.forces, self.gap, self.support = [], [], []

    def sample(self, check=False):
        sc = self.sc
        c = sc.obj.get_contacts(is_padded=True)
        a, b, mask, force, normal = (
            scene.cpu(c[k]) for k in ("link_a", "link_b", "valid_mask", "force_a", "normal")
        )
        ok = mask.astype(bool) & ((a == sc.obj_link) | (b == sc.obj_link))
        other = np.where(a == sc.obj_link, b, a)
        fn = np.abs((force * normal).sum(-1))
        self.forces.append(np.stack([np.where(ok & (other == j), fn, 0).sum(1) for j in self.tips], 1))
        if check:
            lo, hi = sc.table_links
            touch = (other >= lo) & (other < hi)
            for stand in getattr(sc, "stand", ()):
                touch |= (other >= stand.link_start) & (other < stand.link_end)
            if self.blocks is None:
                center, rot = sc.object_pose()
                gap = center[:, 2] + (rot[:, 2] @ self.vertices.T).min(1)
            else:
                rot = scene.quat_to_mat(scene.cpu(sc.obj.get_quat()))
                center = scene.cpu(sc.obj.get_pos()) - np.einsum("nij,nj->ni", rot, self.blocks.offset)
                by_mesh = np.split(rot[:, 2], len(self.blocks.ids))
                gap = center[:, 2] + np.concatenate(
                    [(z @ self.blocks.hull[o].T).min(1) for z, o in zip(by_mesh, self.blocks.ids)]
                )
            self.gap.append(gap - scene.TABLE_TOP_Z)
            self.support.append((ok & touch).any(1))

    def results(self, valid):
        return summarize(self.forces, self.limits, self.gap, self.support, valid)


def verify_assets():
    manifest = L.K.read(L.ROOT / "protocol.json")
    for path, key in [
        (L.FROZEN, "pose"),
        (L.data.SPLIT, "split"),
        (L.D.TABLE, "table"),
        (L.ROOT / "prepare.json", "meshes"),
    ]:
        if L.K.digest(path) != manifest[key]:
            raise ValueError(path)
    for name, key in L.K.read(L.ROOT / "force.json").items():
        if L.K.digest(L.ROOT / name) != key:
            raise ValueError(name)
    if manifest["seeds"]["test"] != SEED or L.N != N:
        raise ValueError("评测协议不一致")
