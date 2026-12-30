"""复用 E 的分批并行与首抓执行器，F 使用独立的观测、计划、碰撞接口和结果缓存。"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from risk_mvp import scene
from risk_mvp.frontend import hundred_e_jobs as W, surface_cloud as cloud, surface_check
from risk_mvp.frontend.hundred_e_jobs import H, D, G, J, DEV, N

ROOT = Path("outputs/risk_mvp/hundred_F")
_digest = W.digest
_simulate = W.simulate_batch
_evaluate_object = H.evaluate_object


def digest(data):
    if isinstance(data, list) and data and isinstance(data[0], dict) and "env_points" in data[0]:
        return cloud.digest_observations(data)
    return _digest(data)


def geometry(oid, items, path):
    with patch.dict(D.phone15.SUPPORTS, G.SUPPORTS):
        D.install(items)
    with patch.object(D.objects, "mesh_path", return_value=path):
        info = D.objects.load(oid)
    lift = info.get("stand", {}).get("lift", 0.0)
    origin = np.array([*scene.OBJECT_XY, scene.TABLE_TOP_Z + lift + info["extent_m"][2] / 2 + 0.001])
    return info, origin


def plan_batch(folder, oid):
    items, path = W.inputs(oid)
    info, origin = geometry(oid, items, path)
    points = cloud.sample_surface(info["mesh"])
    env = cloud.environment(info)

    def first(name, lays, view, seed):
        return cloud.observations(name, lays, seed, points, env, view.centers)

    # spawn 的子进程要在本地安装新接口，且先于 policy.py 的导入。
    with surface_check.installed(), patch.object(W, "digest", digest), patch.object(
        H, "first_observations", first
    ):
        policy = H.load_policy(folder / "policy.py")
        for seed in DEV:
            dest = folder / str(seed) / oid / "plans.json"
            if not dest.exists():
                lays = D.layouts(H.layouts, items)(oid, N, seed)
                view = SimpleNamespace(centers=W.centers(origin, lays))
                J.save(dest, W.choose(oid, policy, lays, view, seed))
    return oid


def contact_summary(sc, raw):
    """沿每个真实接触的法向分解力，内壁受力可以背离物体中心。"""
    a, b = (scene.cpu(raw[k]).astype(int) for k in ("link_a", "link_b"))
    valid = scene.cpu(raw["valid_mask"]).astype(bool)
    force, pos, normal = (scene.cpu(raw[k]) for k in ("force_a", "position", "normal"))
    obj = sc.obj_link
    on_object = np.where((a == obj)[..., None], force, -force)
    projected = (on_object * normal).sum(axis=-1)
    inward = np.where((projected < 0)[..., None], -normal, normal)
    fn = np.abs(projected)

    def either(idx):
        return (a == idx) | (b == idx)

    def links(start, end):
        return ((a >= start) & (a < end)) | ((b >= start) & (b < end))

    output = {}
    fingertips = np.zeros_like(valid)
    for name, link in sc.finger_link.items():
        finger = either(link.idx)
        fingertips |= finger
        mask = valid & finger & either(obj)
        weights = np.where(mask, fn, 0.0)
        total = weights.sum(1)
        weights = np.where((total > 1e-6)[:, None], weights, mask.astype(float))
        pt = (pos * weights[..., None]).sum(1) / np.maximum(weights.sum(1), 1e-9)[:, None]
        n = (inward * weights[..., None]).sum(1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        tangent = (on_object * mask[..., None]).sum(1) - n * total[:, None]
        output[name] = dict(
            fn=total, point=pt, normal=n, has=mask.any(1), tangential=np.linalg.norm(tangent, axis=1)
        )
    robot = valid & links(*sc.robot_links)
    support = links(*sc.table_links)
    for stand in getattr(sc, "stand", ()):
        support |= links(stand.link_start, stand.link_end)
    magnitude = np.linalg.norm(force, axis=-1)
    output["table_robot_N"] = np.where(robot & support, magnitude, 0.0).sum(1)
    output["other_robot_obj_N"] = np.where(robot & either(obj) & ~fingertips, magnitude, 0.0).sum(1)
    return output


def simulate_batch(folder, oid, seeds):
    # 在真实场景上独立构造观测并由 E 执行器核验摘要。执行手腕目标必须使用该次测得的中心。
    samples = None
    seen = None

    def first(name, lays, runner, seed):
        nonlocal samples, seen
        if samples is None:
            info = runner.sc.info
            samples = (cloud.sample_surface(info["mesh"]), cloud.environment(info))
        seen = cloud.observations(name, lays, seed, *samples, runner.centers)
        return seen

    def replay(name, fixed, lays, runner, seed):
        stream = iter(seen)

        def observe(center, hull, rng, attempt=0):
            if attempt:
                raise ValueError("只允许首次抓取")
            return next(stream)

        sc = runner.sc

        def contacts():
            return contact_summary(sc, sc.robot.get_contacts(is_padded=True))

        with patch.object(H.api, "observe", observe), patch.object(sc, "finger_contacts", contacts):
            rows = _evaluate_object(name, fixed, lays, runner, seed)
        if next(stream, None) is not None:
            raise ValueError("观测未完整回放")
        return rows

    with patch.multiple(W, ROOT=ROOT, digest=digest), patch.multiple(
        H, first_observations=first, evaluate_object=replay
    ):
        _simulate(folder, oid, seeds)


def evaluate(folder, cpu, gpu):
    # 主进程只分派 F 的顶层函数。结果绝不写入旧版目录。
    with patch.multiple(W, ROOT=ROOT, plan_batch=plan_batch, simulate_batch=simulate_batch):
        W.evaluate(folder, cpu, gpu)
