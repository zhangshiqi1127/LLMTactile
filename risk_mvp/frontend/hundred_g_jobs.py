"""G 固定两件训练物体，每个摆放独立选姿，每个种子仍是 24 个并行环境。"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import multiprocessing
from pathlib import Path
from unittest.mock import patch

from risk_mvp import scene
from risk_mvp.frontend import hundred_f_jobs as F, local_search, surface_check, surface_cloud
from risk_mvp.frontend.hundred_g_contacts import record_contacts
from risk_mvp.frontend import hundred_g_assets as A
from risk_mvp.frontend.hundred_g_assets import ROOT, IDS, PLASTIC
from risk_mvp.frontend.hundred_f_jobs import W, H, D, J, DEV, N
from risk_mvp.frontend import censor_k as K

ARCHIVE = Path("tmp-hundred-F-review/rounds")


def observations(oid):
    items, path = A.inputs(oid)
    info, origin = F.geometry(oid, items, path)
    points = surface_cloud.sample_surface(info["mesh"])
    env = surface_cloud.environment(info)
    for seed in DEV:
        lays = D.layouts(H.layouts, items)(oid, N, seed)
        obs = surface_cloud.observations(oid, lays, seed, points, env, W.centers(origin, lays))
        yield seed, lays, obs


@lru_cache(maxsize=1)
def program(path):
    return H.load_policy(path)


def plan_one(directory, obs):
    # 每个进程独立载入策略。决策只接触带噪观测，不能看到编号、种子或回合。
    before = surface_cloud.digest_observations([obs])
    with surface_check.installed():
        module = program(directory / "policy.py")
        ranked, log = local_search.evaluate(
            obs, module.Search(obs), module.propose_local, module.propose_general, module.cost
        )
    if surface_cloud.digest_observations([obs]) != before:
        raise ValueError("策略修改了观测")
    pick = dict(index=0, needs=[round(score, 5) if score != float("inf") else None for _, score in ranked])
    return dict(observed=before, plan=ranked[0][0], pick=pick, audit=log)


def batch_folder(directory, oid, seed):
    if oid not in IDS or seed not in DEV:
        raise ValueError("仅允许固定开发种子")
    return directory / str(seed) / oid


def assemble(directory, oid, seed, lays, obs):
    folder = batch_folder(directory, oid, seed)
    if len(obs) != N or len(lays) != N:
        raise ValueError("需要整批摆放")
    plans, picks, audits = [], [], []
    for i, x in enumerate(obs):
        result = K.read(folder / "decisions" / f"{i}.json")
        if result["observed"] != surface_cloud.digest_observations([x]) or lays[i]["layout"] != i:
            raise ValueError("选姿观测或摆放顺序改变")
        plans.append(result["plan"])
        picks.append(result["pick"])
        audits.append(result["audit"])
    observed = surface_cloud.digest_observations(obs)
    key = W.digest([oid, seed, lays, observed, plans])
    J.save(folder / "plans.json", dict(plans=plans, picks=picks, observed=observed, key=key, audits=audits))
    return key


def reuse(oid, seed, key):
    # 与 F 执行动作完全相同才复用。历史没有接触快照的回合只统计原始拿稳数。
    with patch.object(W, "ROOT", ROOT):
        dest = W.cache_path(oid, seed, key)
    if dest.is_file():
        return True
    if oid != PLASTIC:
        return False
    for v in ("v2", "v1"):
        source = batch_folder(ARCHIVE / v, oid, seed)
        plan = K.read(source / "plans.json")
        if plan["key"] == key:
            raw = K.read(source / "results.json")
            if raw["key"] != key:
                raise ValueError("旧版缓存不一致")
            W.validate_rows(raw["records"], oid)
            J.save(dest, dict(raw, source="F-" + v))
            return True
    return False


def simulate(directory, oid, seed):
    batch_folder(directory, oid, seed)
    with patch.object(F, "ROOT", ROOT), record_contacts(), A.scene_for(
        oid, batch_folder(directory, oid, seed)
    ):
        F.simulate_batch(directory, oid, [seed])


def evaluate(directory, cpu, gpu):
    D.P.require_5090()
    ctx = multiprocessing.get_context("spawn")
    jobs = {}
    with (
        ProcessPoolExecutor(max_workers=cpu, mp_context=ctx) as planners,
        ProcessPoolExecutor(max_workers=gpu, mp_context=ctx) as sims,
    ):
        groups = {}
        todo = {}
        built = False

        def run_if_ready(oid, seed):
            nonlocal built
            lays, obs = groups[oid, seed]
            key = assemble(directory, oid, seed, lays, obs)
            if reuse(oid, seed, key):
                print(directory.name, oid, seed, "复用整批相同计划", flush=True)
                return
            if not built:
                scene.build()
                scene.build_platform()
                built = True
            jobs[sims.submit(simulate, directory, oid, seed)] = oid, seed

        remaining = {}
        for oid in IDS:
            for seed, lays, obs in observations(oid):
                groups[oid, seed] = lays, obs
                remaining[oid, seed] = 0
                for i, x in enumerate(obs):
                    dest = batch_folder(directory, oid, seed) / "decisions" / f"{i}.json"
                    if not dest.is_file():
                        todo[planners.submit(plan_one, directory, x)] = (oid, seed, dest)
                        remaining[oid, seed] += 1
                if not remaining[oid, seed]:
                    run_if_ready(oid, seed)
        for future in as_completed(todo):
            oid, seed, dest = todo[future]
            J.save(dest, future.result())
            remaining[oid, seed] -= 1
            if not remaining[oid, seed]:
                run_if_ready(oid, seed)
        for future in as_completed(jobs):
            future.result()
            print(directory.name, jobs[future], "首抓完成", flush=True)
