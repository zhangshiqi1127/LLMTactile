"""hundred-L. Frozen K/E PoseCoder -> eight force levels -> Full, two labels per episode."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import multiprocessing
import os
import shutil

import numpy as np
import torch

from risk_mvp import scene
from risk_mvp.frontend import (
    dataset98 as data, gentle99 as base, hundred_e_jobs as W,
    hundred_k_jobs as jobs, hundred_h_hold as monitor,
)
from risk_mvp.frontend.gentle99 import A, D, J, K, N, COLLECT

ROOT = J.ROOT.parent / "hundred_L"
SOURCE = J.ROOT
FROZEN = ROOT / "frozen.py"
SEEDS = {"test": 8002, "train": 7003}
H = J.H


def select():
    train = set(data.split()["train"])
    pose = K.read(jobs.ROOT / "pose.json")
    ref = K.read(jobs.ROOT / "reference.json")
    best = K.read(jobs.ROOT / "rounds" / f"v{pose['round']}" / "feedback.json")
    for scores in (ref, best["objects"]):
        if set(scores) != train or any(sum(x["counts"].values()) != 48 for x in scores.values()):
            raise ValueError("训练分母不符")
    e, k = sum(x["held"] for x in ref.values()), best["held"]
    if (k != sum(pose["dev_held"]) or k != sum(x["held"] for x in best["objects"].values())
            or k - e != pose["delta"] or K.digest(jobs.ROOT / "frozen.py") != pose["sha256"]
            or K.digest(jobs.archive.PARENT / "frozen.py") != jobs.archive.PARENT_SHA):
        raise ValueError("K/E 冻结结果不符")
    source = jobs.ROOT if k > e else jobs.archive.PARENT
    return source / "frozen.py", dict(E=e, K=k, selected=source.name)


def prepare():
    ROOT.mkdir(exist_ok=True)
    policy, scores = select()
    print("①", scores, flush=True)
    if not FROZEN.exists():
        shutil.copyfile(policy, FROZEN)
    if K.digest(FROZEN) != K.digest(policy):
        raise ValueError("禁止混用历史策略")
    K.freeze(ROOT / "pose.json", dict(**scores, sha256=K.digest(policy), md5=H.file_md5(policy)))
    ids = data.catalog()
    ready = K.read(SOURCE / "prepare.json")
    for oid in ids:
        if K.digest(D.mesh_path(SOURCE, oid)) != ready[oid]["mesh"]:
            raise ValueError(oid)
    K.freeze(ROOT / "prepare.json", {o: ready[o] for o in ids})
    vision = K.read(SOURCE / "vision.json")
    for name in base.INPUTS:
        if K.digest(SOURCE / name) != vision[name]:
            raise ValueError(name)
        value = K.read(SOURCE / name)
        K.freeze(ROOT / name, {o: value[o] for o in ids})
    K.freeze(ROOT / "vision.json", {f: K.digest(ROOT / f) for f in base.INPUTS})
    K.freeze(ROOT / "protocol.json", dict(
        split=K.digest(data.SPLIT), table=K.digest(D.TABLE), seeds=SEEDS, collect=COLLECT,
        vision=K.digest(ROOT / "vision.json"), pose=K.digest(FROZEN), margin=A.R.FACTOR,
        levels=K.LEVELS, meshes=K.digest(ROOT / "prepare.json"), attempts=1,
        centered=sorted(data.CENTERED), mode="moduleB_fb_q", damage=True,
    ))


def plan_path(oid, seed):
    return ROOT / "plans" / str(seed) / oid / "plans.json"


def reuse(oid, chosen, lays, view):
    # D 的执行日志对关节角做过舍入。用同一份观测恢复精确计划，只比较完整批次。
    if oid in data.CENTERED or not (SOURCE / "parts/data" / oid).is_dir():
        return False
    protocol = K.read(SOURCE / "protocol.json")
    old = SOURCE / "frozen.py"
    if (protocol["force_levels"] != K.LEVELS or protocol["collect"] != COLLECT
            or protocol["table"] != K.digest(D.TABLE) or protocol["layouts"] != N
            or any(K.digest(p) != h for p, h in protocol["files"].items())
            or K.digest(old) != K.read(SOURCE / "pose.json")["sha256"]):
        return False
    # 廉价排除显然不同的批次，舍入日志不作为相同的证明。
    first = SOURCE / "parts/data" / oid / next(iter(K.LEVELS)) / "results.json"
    if not first.exists():
        return False
    if [H.plan_json(H.api.validate(p)[0]) for p in chosen["plans"]] != [
            r["attempts"][0]["plan"] for r in K.read(first)["records"]]:
        return False
    past = W.choose(oid, H.load_policy(old), lays, view, COLLECT)
    if past["key"] != chosen["key"]:
        return False
    parts = {}
    for level in K.LEVELS:
        src = SOURCE / "parts/data" / oid / level
        if not (src / "results.json").exists():
            return False
        rows = J.check_part(src, "data", oid, COLLECT, old, level)
        if any(H.plan_json(H.api.validate(p)[0]) != r["attempts"][0]["plan"]
               for p, r in zip(past["plans"], rows)):
            return False
        parts[level] = K.read(src / "results.json")
    for level, part in parts.items():
        part.update(reused_from="hundred_D", original_md5=part["policy_md5"],
                    policy_md5=H.file_md5(FROZEN), picks=chosen["picks"], key=chosen["key"])
        J.save(ROOT / "parts/data" / oid / level / "results.json", part)
    return True


def plan(oid, seed):
    path = plan_path(oid, seed)
    if path.exists():
        return
    items = {oid: data.catalog()[oid]}
    hull, center = W.geometry(oid, items, D.mesh_path(SOURCE, oid))
    if oid == D.EGG:
        _, egg = D.egg_stand.poses((*scene.OBJECT_XY, scene.TABLE_TOP_Z))
        center = np.asarray(egg["pos"])
    lays = data.layouts(H.layouts, items)(oid, N, seed)
    view = SimpleNamespace(hull=hull, centers=W.centers(center, lays))
    policy = H.load_policy(FROZEN)
    box = jobs.bounds(D.objects.CATALOG[oid].get("stand"))
    if box and K.read(ROOT / "pose.json")["selected"] == "hundred_K":
        edited = policy
        policy = SimpleNamespace(candidates=lambda obs: edited.candidates(
            dict(obs, support_box=np.asarray(box, float))))
    chosen = W.choose(oid, policy, lays, view, seed)
    cached = seed == COLLECT and reuse(oid, chosen, lays, view)
    J.save(path, dict(chosen, reused=cached, support_box=box))


@contextmanager
def current():
    with (patch.multiple(base, ROOT=ROOT, FROZEN=FROZEN, G=data, SEEDS=SEEDS,
                         verify=base.verify_pose),
          patch.multiple(J, ROOT=ROOT, G=data, SEEDS=SEEDS)):
        yield


@contextmanager
def keep_observer():
    """分段提起会删除实例上的 step。每组手型结束后恢复外层离台记录器。"""
    original = A.FB.staged_lift

    @contextmanager
    def staged(sc, loop):
        saved = {k: vars(sc)[k] for k in ("step", "ik") if k in vars(sc)}
        try:
            with original(sc, loop):
                yield
        finally:
            vars(sc).update(saved)

    with patch.object(A.FB, "staged_lift", staged):
        yield


def simulate(task):
    stage, oid, seed, policy, levels = task
    A.P.require_5090()
    A.FB.install()
    chosen = K.read(plan_path(oid, seed))
    observations = []
    stream = iter(chosen["plans"])

    def replay(obs):
        observations.append(obs)
        if len(observations) == N:
            lays = data.layouts(H.layouts, data.catalog())(oid, N, seed)
            if W.digest([oid, seed, lays, W.digest(observations), chosen["plans"]]) != chosen["key"]:
                raise ValueError(f"{oid} 实际观测与计划不一致")
            J.save(plan_path(oid, seed).with_name("verified.json"), chosen["key"])
        return next(stream)

    picker = SimpleNamespace(plan=replay, log=chosen["picks"])
    dataset = SimpleNamespace(catalog=data.catalog, layouts=data.layouts, phone15=D.phone15,
                              P=A.P, mesh_path=lambda root, o: D.mesh_path(SOURCE, o))
    group = SimpleNamespace(split=data.split, SUPPORTS=data.SUPPORTS,
                            scene_assets=lambda root, items: data.scene_assets(SOURCE, items))
    with (current(), keep_observer(), patch.multiple(J, D=dataset, G=group),
          patch.object(J.PS, "Picker", return_value=picker),
          monitor.record_hold() if stage == "eval" else nullcontext(),
          patch.object(H, "evaluate_object", monitor.F._evaluate_object)):
        J.job(stage, oid, seed, policy, levels)


def batches(stage, split, workers):
    ids = data.split()[split]
    seed = COLLECT if stage == "data" else SEEDS[split]
    if split == "test":
        os.environ["FRONTEND_HOLDOUT"] = "1"
    else:
        os.environ.pop("FRONTEND_HOLDOUT", None)
    ctx = multiprocessing.get_context("spawn")
    scene.build()
    scene.build_platform()
    with (ProcessPoolExecutor(min(16, len(ids)), mp_context=ctx) as cpu,
          ProcessPoolExecutor(workers, mp_context=ctx) as gpu):
        plans = {cpu.submit(plan, o, seed): o for o in ids}
        sims = {}
        for i, future in enumerate(as_completed(plans), 1):
            future.result()
            oid = plans[future]
            print(stage, split, "选姿", i, len(ids), oid, flush=True)
            for t in J.pending(stage, [oid], [seed], FROZEN, 8):
                sims[gpu.submit(simulate, t)] = oid
        for i, future in enumerate(as_completed(sims), 1):
            future.result()
            print(stage, split, "仿真", i, len(sims), sims[future], flush=True)
    for oid in ids:
        path = plan_path(oid, seed)
        p = K.read(path)
        if not p["reused"] and K.read(path.with_name("verified.json")) != p["key"]:
            raise ValueError(oid)
    if stage == "data":
        ref = None
        for name in K.LEVELS:
            rows = base.merge(stage, split, ids, seed, name)
            if ref is not None:
                A.check_match(ref, rows)
            ref = rows
        print("② 完成", len(ids)*N*len(K.LEVELS), flush=True)
        return
    return base.merge(stage, split, ids, seed)


def verify_eval(rows, split):
    ids = data.split()[split]
    if [(r["object"], r["layout"]) for r in rows] != [(o, i) for o in ids for i in range(N)]:
        raise ValueError("分组或摆放错误")
    items = data.catalog()
    k = K.read(ROOT / "need.json")["k"]
    for r in rows:
        att = r["attempts"][0]
        fm = att["force_module"]
        item = items[r["object"]]
        need = A.N.need_N(k[str(len(att["plan"]["press"]))], item["mass_kg"])
        check = r["hold_check"]
        if (r["mu"] != round(item["mu"], 3) or fm["slip_tightens"]
                or abs(fm["need_N"] - need) > .00051
                or abs(fm["q_lo_N"] - min(need, fm["q_hi_N"])) > .0011
                or check["frames"] != 120 or check["hz"] != 60
                or att["broke"] != (r["first"] == "broke")):
            raise ValueError(f"{r['object']} 力控、判损或保持记录错误")


def counts(rows):
    old = sum(r["first"] == "held" for r in rows)
    new = sum(r["hold_check"]["held"] and not r["attempts"][0]["broke"] for r in rows)
    return len(rows), old, new, sum(r["first"] == "broke" for r in rows)


def report(test, train):
    seen = set(K.read(data.SPLIT)["test_seen_in_hundred_a_train"])
    other = [r for r in test if r["object"] not in seen]
    early = [r for r in test if r["object"] in seen]
    if [len(x) for x in (test, other, early, train)] != [936, 672, 264, 1416]:
        raise ValueError("分组分母不符")
    scores = K.read(ROOT / "pose.json")
    cached = sum(K.read(plan_path(o, COLLECT))["reused"] for o in data.split()["train"]) * N * 8
    lines = [
        "# hundred-L · GentleDexGrasp 首抓无损成功率", "",
        "| 分组 | 回合 | 原判据 | 完整离台 2 秒 | 损伤 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, rows in (("测试 39 件", test), ("其中未参加早期训练 28 件", other),
                       ("其中参加早期训练 11 件", early), ("训练 59 件新摆放", train)):
        n, old, new, damage = counts(rows)
        lines.append(f"| {name} | {n} | {old} ({old/n:.2%}) | {new} ({new/n:.2%}) | {damage} |")
    lines += [
        "", f"训练首抓拿稳共 2832 次，E v5 成功 {scores['E']} 次，K 最佳成功 {scores['K']} 次。"
        f"冻结 {scores['selected']}，SHA-256 为 `{scores['sha256']}`。",
        f"沿用 Astra 判断，八档采集 11328 次，复用 {cached} 次，新仿真 {11328-cached} 次。"
        f"59 件校准防滑下限，系数为 {K.read(ROOT / 'need.json')['k']}。五个成员各训练 3000 步。",
        "测试种子 8002，训练验证种子 7003。开启在线更新、分力器、持续判损和防滑下限，"
        "保留 10% 控制余量，关闭滑移主动加力。软体按刚体仿真。均为首抓，同回合记录两种判据。",
        "原判据沿用中心抬升超过 35 mm、无提前接触和施力指保持接触要求。"
        "新判据要求提起末及随后 120 帧最低点高于桌面、不碰桌或支座且持续有指端接触。两种均排除损伤。",
        "测试物体曾参与历史评测，28 件分组仅表示未参与早期训练。"
        f"完整记录保存在 5090 的 `{ROOT}`。",
    ]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    A.P.require_5090()
    if A.R.FACTOR != .90 or A.P.MEMBERS != 5 or A.P.STEPS != 3000 or len(K.LEVELS) != 8:
        raise ValueError("力控配置变化")
    prepare()
    with current():
        base.verify_pose()
        free = torch.cuda.mem_get_info()[0] / 2**30
        workers = min(8, max(1, int((free - 3) / 3.5)))
        print("② 八档采集", flush=True)
        batches("data", "train", min(workers, int(os.getenv("HL_DATA", "4"))))
        print("③ 五成员训练", flush=True)
        base.fit(5)
        with base.current():
            A.verify_force()
        if K.read(ROOT / "training.json")["objects"] != data.split()["train"]:
            raise ValueError("训练集不一致")
        print("④ 测试集", flush=True)
        test = batches("eval", "test", workers)
        verify_eval(test, "test")
        print("测试完成", counts(test), flush=True)
        print("⑤ 训练集新摆放", flush=True)
        train = batches("eval", "train", workers)
        verify_eval(train, "train")
        report(test, train)


if __name__ == "__main__":
    main()
