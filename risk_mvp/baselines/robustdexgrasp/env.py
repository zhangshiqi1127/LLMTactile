"""按支座类型组织训练批次，测试时逐件复用原场景。"""

from contextlib import contextmanager
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from risk_mvp import scene
from risk_mvp.frontend import contact_b
from .protocol import L, SEED, N, Recorder, FINGERS

ASSETS = Path("ur7e_xhand_sim/generated").resolve()
SCALE = np.array([0.005] * 6 + [0.015] * 12)
OPEN = np.array([1.1, 0.1, 0.25, 0, 0.15, 0.25, 0.15, 0.25, 0.15, 0.25, 0.15, 0.25])
TIPS = [3, 6, 8, 10, 12]
HAND = [
    "right_hand_link",
    "right_hand_thumb_bend_link",
    "right_hand_thumb_rota_link1",
    FINGERS["thumb"],
    "right_hand_index_bend_link",
    "right_hand_index_rota_link1",
    FINGERS["index"],
    "right_hand_mid_link1",
    FINGERS["middle"],
    "right_hand_ring_link1",
    FINGERS["ring"],
    "right_hand_pinky_link1",
    FINGERS["pinky"],
]


def groups():
    train = L.data.split()["train"]
    return [[o for o in train if (o in L.data.SUPPORTS) == support] for support in (False, True)]


@contextmanager
def batch(ids, count, test=False):
    import genesis as gs

    if test:
        if (
            len(ids) != 1
            or count != N
            or ids[0] not in L.data.split()["test"]
            or os.getenv("FRONTEND_HOLDOUT") != "1"
        ):
            raise ValueError("正式评测要求每件测试物体 24 个摆放")
    elif not ids or not any(set(ids) <= set(g) for g in groups()):
        raise ValueError("训练只允许同类支座的训练物体")
    robot = ASSETS / "ur7e_xhand.urdf", L.K.read(ASSETS / "tactile_layout.json")
    catalog = L.data.catalog()
    items = {o: catalog[o] for o in ids}
    meta = L.K.read(L.ROOT / "prepare.json")
    for o in ids:
        if L.K.digest(L.D.mesh_path(L.SOURCE, o)) != meta[o]["mesh"]:
            raise ValueError(o)
    with (
        patch.object(scene, "build", return_value=robot),
        patch.object(scene, "build_platform", return_value=(ASSETS / "platform.urdf", None)),
        L.data.scene_assets(L.SOURCE, items),
    ):
        info = {o: L.D.objects.load(o) for o in ids}
        add = gs.Scene.add_entity

        def variants(world, morph, *a, **kw):
            if len(ids) > 1 and isinstance(morph, gs.morphs.Mesh) and not morph.fixed:
                morph = [
                    gs.morphs.Mesh(file=info[o]["path"], pos=morph.pos, convexify=True) for o in ids
                ]
            return add(world, morph, *a, **kw)

        with patch.object(gs.Scene, "add_entity", variants):
            sc = scene.GraspScene(ids[0], len(ids) * count, backend="gpu")
    # 退出临时挂接再交出场景，允许两批同时常驻且物体加载器互不覆盖。
    try:
        if len(ids) == 1:
            contact_b.check_scene(sc, items[ids[0]]["mu"])
        else:
            # Genesis 把各物体按加入顺序连续分配给相同数量的并行环境。
            if len(sc.obj.morphs) != len(ids):
                raise ValueError("批次物体数量不一致")
            sc.obj.set_friction(1.0)
        yield Batch(sc, ids, info, items, count, test)
    finally:
        sc.scene.destroy()


def pregrasp(sc, obs):
    # 绕竖轴采样十个朝向。XHand 掌心相对腕部的标定来自手部坐标系。
    center = np.stack([x["center"] for x in obs])
    yaw = np.arange(10) * np.pi / 5
    rot = Rotation.from_euler("z", yaw[:, None])
    wrist = (rot * Rotation.from_quat([0.8191520443, 0, -0.5735764364, 0])).as_quat()[:, [3, 0, 1, 2]]
    axis = rot.apply([1, 0, 0])
    widths = np.stack([np.ptp(x["points"] @ axis.T, axis=0) for x in obs])
    goals = center[:, None, :] + rot.apply([0.085, 0.016, 0.25])[None]
    qs, costs, oks = [], [], []
    for i in range(len(yaw)):
        q, err = sc.ik(goals[:, i], np.tile(wrist[i], (sc.E, 1)))
        ok = (np.linalg.norm(err[:, :3], axis=1) < 0.001) & (np.linalg.norm(err[:, 3:], axis=1) < 0.01)
        ok &= np.isfinite(q).all(1)
        qs.append(q)
        costs.append(
            np.where(ok, 5 * widths[:, i] + 0.05 * np.linalg.norm(q - sc.home[:6], axis=1), np.inf)
        )
        oks.append(ok)
    best = np.argmin(costs, axis=0)
    valid = np.any(oks, axis=0)
    target = np.tile(sc.home, (sc.E, 1))
    target[valid, :6] = np.stack(qs)[best, np.arange(sc.E)][valid]
    target[valid, 6:] = OPEN
    return np.clip(target, sc.lower, sc.upper), valid


class Batch:
    def __init__(self, sc, ids, info, items, count, test):
        self.sc, self.ids, self.info, self.items = sc, ids, info, items
        self.count, self.test = count, test
        self.hand = [sc.robot.get_link(name).idx for name in HAND]
        self.arm = [sc.robot.get_joint(name).link.idx for name in scene.ARM_JOINTS]
        self.offset = np.repeat([info[o]["offset"] for o in ids], count, 0)
        self.hull = {o: np.asarray(info[o]["mesh"].convex_hull.vertices) for o in ids}
        self.mu = np.repeat([items[o]["mu"] for o in ids], count)
        self.mass = np.repeat([items[o]["mass_kg"] for o in ids], count)
        self.rng = None

    def reset(self, seed, student=False, validate=False):
        sc = self.sc
        if self.test != (seed == SEED):
            raise ValueError("评测种子隔离")
        self.rng = np.random.default_rng(seed)
        self.student = student and not (self.test or validate)
        self.lays, obs, origins = [], [], []
        draw = L.data.layouts(L.H.layouts, self.items)
        for o in self.ids:
            with patch.object(L.H, "threshold_range", lambda oid: self.items[oid]["damage_N"]):
                lays = draw(o, self.count, seed)
            base = sc.center0.copy()
            if len(self.ids) > 1:
                base[2] = (
                    scene.TABLE_TOP_Z
                    + self.info[o].get("stand", {}).get("lift", 0)
                    + self.info[o]["extent_m"][2] / 2
                    + 0.001
                )
            centers = L.W.centers(base, lays)
            view = SimpleNamespace(hull=self.hull[o], centers=centers)
            obs.extend(L.H.first_observations(o, lays, view, seed))
            origins.extend(centers)
            self.lays.extend(lays)
        if self.test:
            frozen = L.K.read(L.plan_path(self.ids[0], seed))
            self.key = L.W.digest([self.ids[0], seed, self.lays, L.W.digest(obs), frozen["plans"]])
            if self.key != frozen["key"]:
                raise ValueError("首抓观测未对齐")
        self.center = np.stack(origins)
        yaw = np.deg2rad([x["yaw_deg"] for x in self.lays])
        sc.reset(self.center, yaw)
        if len(self.ids) > 1:
            sc.obj.set_pos(
                self.center + Rotation.from_euler("z", yaw[:, None]).apply(self.offset),
                zero_velocity=True,
            )
            friction = self.mu
            if self.student:
                friction = self.mu * self.rng.uniform(0.8, 1.2, sc.E)
            sc.obj.set_friction_ratio(friction[:, None], [0])
            geom = [g.idx for g in sc.obj.geoms]
            actual = scene.cpu(sc.scene.rigid_solver.get_geoms_friction_ratio())[:, geom]
            if not np.allclose(actual, friction[:, None]):
                raise ValueError("训练摩擦系数回读不符")
        else:
            sc.set_friction(self.mu)
        self.effective_mass = self.mass * np.array([x["mass_factor"] for x in self.lays])
        sc.set_mass(self.effective_mass)
        if not np.allclose(scene.cpu(sc.obj.get_mass()), self.effective_mass, rtol=1e-4):
            raise ValueError("质量回读不符")
        sc.set_gains()
        if self.student:
            for gains, setter in [(sc.kp, sc.robot.set_dofs_kp), (sc.kv, sc.robot.set_dofs_kv)]:
                setter(
                    gains * (1 + self.rng.uniform(-1, 1, (sc.E, 18)) * np.repeat([0.05, 0.1], [6, 12])),
                    sc.idx,
                )
        self.points = np.stack(
            [(x["points"] + x["center"])[np.arange(256) % len(x["points"])] for x in obs]
        )
        self.limits = np.asarray([x["threshold_N"] for x in self.lays])
        self.rec = Recorder(sc, self.lays) if self.test else None
        self.first, self.valid = pregrasp(sc, obs)
        if self.test:
            sc.step(sc.target, 10)
            for j in range(1, 121):
                u = j / 120
                sc.step(sc.home + u * u * (3 - 2 * u) * (self.first - sc.home))
                self.rec.sample()
        else:
            sc.robot.set_dofs_position(self.first, sc.idx, zero_velocity=True)
            sc.step(self.first, 10)
        self.initial_quat = scene.cpu(sc.wrist.get_quat()).copy()
        return self.valid
