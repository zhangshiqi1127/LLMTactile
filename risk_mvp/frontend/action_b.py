"""action-B。先离线核对全部输入，只对 39 件测试物体执行一次直接位置动作。"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from functools import partial
import multiprocessing
import os
from pathlib import Path

import numpy as np
import torch

from risk_mvp import astra_model, scene
from risk_mvp.baselines import lift_trace
from risk_mvp.baselines.robustdexgrasp import protocol as five
from risk_mvp.frontend import action_a as A, action_inputs as inputs, astra_action as action
from risk_mvp.frontend.hundred_l import D, K, W, data
from risk_mvp.frontend import hundred_l as L
from risk_mvp.frontend.gentle99_jobs import save

ROOT = Path("outputs/risk_mvp/action_B")
SEED, N = 8002, 24
TICKS = sum(A.TICKS) + sum(A.slip_reflex.LIFT_STAGES) + A.HOLD_TICKS


def prepare():
    groups = data.split()
    if (
        len(groups["train"]) != 59
        or len(groups["test"]) != 39
        or len(set(groups["train"] + groups["test"])) != 98
        or L.SEEDS != {"train": 7003, "test": SEED}
        or L.N != N
    ):
        raise ValueError("需要 hundred-L 原 59/39 分组和 24 个摆放")
    print("① 只读核对 98 件输入及 2352 个原摆放", flush=True)
    batches = inputs.check()
    if list(batches) != groups["test"]:
        raise ValueError("测试名单与原分组不符")
    objects = {}
    for oid, b in batches.items():
        keys = [A.request_key(action.prompt(x, b["card"]), b["photo"]) for x in b["obs"]]
        if len(keys) != N or len(b["layouts"]) != N:
            raise ValueError(f"{oid} 缺少摆放")
        objects[oid] = dict(
            requests=keys,
            key=b["key"],
            layouts=W.digest(b["layouts"]),
            observed=W.digest(b["obs"]),
            photo=b["photo"],
            card=b["card"],
        )
    stamp = dict(
        seed=SEED,
        n=N,
        objects=objects,
        attempts=1,
        model=astra_model.MODEL,
        effort=astra_model.EFFORT,
        fingers=list(A.FINGERS),
        source=K.digest(L.ROOT / "protocol.json"),
        files={
            Path(p).name: K.digest(p)
            for p in (
                __file__,
                A.__file__,
                action.__file__,
                inputs.__file__,
                five.__file__,
                lift_trace.__file__,
                A.slip_reflex.__file__,
                scene.__file__,
                D.__file__,
                data.__file__,
            )
        },
    )
    return batches, stamp


def score(rows, lays, forces, gap, support):
    """沿用冻结方法的五指判据。未执行的时间段不参与判损。"""
    n = len(lays)
    steps = np.array([r["steps"] for r in rows])
    valid = np.array([r["status"] == "complete" for r in rows])
    if (
        [r["layout"] for r in rows] != list(range(n))
        or forces.shape != (max(steps), n, 5)
        or not np.isfinite(forces).all()
        or np.any(steps[valid] != TICKS)
        or any(r["status"] not in ("complete", "invalid", "ik") for r in rows)
    ):
        raise ValueError("动作或五指记录不完整")
    limits = np.array([lay["threshold_N"] for lay in lays])
    result = [None] * n
    if valid.any():
        complete = five.summarize(
            forces[:, valid], limits[valid], gap[:, valid], support[:, valid], np.ones(valid.sum(), bool)
        )
        for i, record in zip(np.flatnonzero(valid), complete, strict=True):
            result[i] = dict(record, layout=int(i))
    for i in np.flatnonzero(~valid):
        # 逆运动学可能在执行了一部分动作后失败，仍需核对中断前的实际受力。
        f = forces[: steps[i], i].astype(float)
        sustained = float(np.minimum(np.minimum(f[2:], f[1:-1]), f[:-2]).max(initial=0))
        result[i] = dict(
            layout=int(i),
            valid=False,
            held=False,
            safe=False,
            lost_hold=False,
            damaged=bool(sustained > limits[i]),
            threshold_N=float(limits[i]),
            peak_N=float(f.max(initial=0)),
            sustained_N=sustained,
            ticks=int(steps[i]),
            min_gap_mm=None,
        )
    return result


def execute(sc, lays, centers, observed, decisions, *, folder=None):
    rec = five.Recorder(sc, lays)
    trace = lift_trace.LiftTrace(rec)

    def sample(phase, last, live):
        if phase == "lift":
            trace.tick(last)
        else:
            rec.sample(phase == "hold")
        rec.forces[-1][~live] = 0

    rows = A.drive(sc, lays, centers, observed, decisions, sample)
    for r in rows:
        r["status"] = r.pop("outcome") or "complete"
    n = len(lays)
    raw = dict(
        forces=np.asarray(rec.forces).reshape(-1, n, 5),
        gap=np.asarray(rec.gap).reshape(-1, n),
        support=np.asarray(rec.support, bool).reshape(-1, n),
    )
    if folder is not None:
        lift_trace.save(folder, trace.rows([r["layout"] for r in rows if r["status"] == "complete"]))
    return rows, raw


def worker(oid, lays, obs, decisions, key):
    if oid not in data.split()["test"] or (len(lays), len(obs), len(decisions)) != (N, N, N):
        raise ValueError("只允许测试集的完整单物体批次")
    rows, raw = A.simulate(
        oid, lays, obs, decisions, source=L.SOURCE, seed=SEED, evaluate=partial(execute, folder=ROOT / oid)
    )
    scores = score(rows, lays, **raw)
    folder = ROOT / oid
    np.savez_compressed(folder / "five.npz", **raw)
    save(
        folder / "results.json",
        dict(object=oid, seed=SEED, key=key, layouts=lays, rows=rows, scores=scores),
    )
    return sum(r["safe"] for r in scores)


def verify(oid, entry):
    """从逐帧记录重算本批成绩。缓存和正式结果都必须对应核对过的输入。"""
    folder = ROOT / oid
    done = (folder / "results.json").exists()
    for i, expected in enumerate(entry["requests"]):
        path = folder / f"reply_{i}.json"
        if (done or path.exists()) and K.read(path)["key"] != expected:
            raise ValueError(f"{oid} 第 {i+1} 个回答与输入不符")
    if not done:
        return None
    record = K.read(folder / "results.json")
    if (
        record["object"] != oid
        or record["seed"] != SEED
        or record["key"] != entry["key"]
        or W.digest(record["layouts"]) != entry["layouts"]
        or W.digest(K.read(folder / "observations.json")) != entry["observed"]
    ):
        raise ValueError(f"{oid} 结果与核对记录不匹配")
    with np.load(folder / "five.npz", allow_pickle=False) as raw:
        scores = score(record["rows"], record["layouts"], **raw)
    if len(scores) != N or scores != record["scores"]:
        raise ValueError(f"{oid} 无法从逐帧记录复核成绩")
    return record


def schedule(batches, objects, flags, vision, sims, concurrency):
    """只保持指定数量的请求在途。每凑齐一件立即送仿真，不等其余物体。"""
    todo = iter((o, i) for o in batches for i in range(N))
    decisions = {o: [None] * N for o in batches}
    done = (39 - len(batches)) * N
    active, jobs = {}, {}
    received = done

    def fill():
        while len(active) < concurrency:
            pair = next(todo, None)
            if pair is None:
                return
            oid, i = pair
            b = batches[oid]
            job = vision.submit(
                A.request,
                ROOT / oid,
                i,
                b["obs"][i],
                b["card"],
                b["image"],
                flags,
                expected=objects[oid]["requests"][i],
            )
            active[job] = pair

    fill()
    while active or jobs:
        ready, _ = wait([*active, *jobs], return_when=FIRST_COMPLETED)
        for job in ready:
            if job in jobs:
                oid = jobs.pop(job)
                safe = job.result()
                done += N
                print(f"{oid} 无损拿稳 {safe}/{N}，已完成 {done}/936", flush=True)
                continue
            oid, i = active.pop(job)
            try:
                decisions[oid][i] = job.result()
            except Exception as exc:
                raise RuntimeError(f"{oid} 摆放 {i+1} 模型服务中断，保留已有回答") from exc
            received += 1
            if received % N == 0:
                print(f"回答已就绪 {received}/936", flush=True)
            if all(d is not None for d in decisions[oid]):
                b = batches[oid]
                jobs[sims.submit(worker, oid, b["layouts"], b["obs"], decisions[oid], b["key"])] = oid
        fill()


def report():
    stamp = K.read(ROOT / "protocol.json")
    ids = data.split()["test"]
    if stamp["seed"] != SEED or stamp["n"] != N or list(stamp["objects"]) != ids or len(ids) * N != 936:
        raise ValueError("不是本轮的 39 件测试物体")
    records = {o: verify(o, stamp["objects"][o]) for o in ids}
    if any(r is None for r in records.values()):
        raise ValueError("未完成 936 次首抓，不生成正式汇总")
    seen = set(K.read(data.SPLIT)["test_seen_in_hundred_a_train"])
    lines = [
        "# action-B · Astra 单次直接控制 XHand",
        "",
        f"已核对 98 件、2352 个摆放。仅评测测试集，种子 {SEED}，每件 24 次首抓。"
        f"{stamp['model']}，{stamp['effort']}。每次直接预测四帧腕姿和 12 个手指关节角，全程位置控制，无重试。",
        "",
        "| 测试组 | 回合 | 拿稳 | 无损拿稳 | 损伤 | 保持期失效 | 动作无效 | 腕位不可达 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in [
        ("全部", ids),
        ("未参加早期训练", [o for o in ids if o not in seen]),
        ("参加过早期训练", [o for o in ids if o in seen]),
    ]:
        scores = [r for o in group for r in records[o]["scores"]]
        actions = [r for o in group for r in records[o]["rows"]]
        counts = [sum(r[k] for r in scores) for k in ("held", "safe", "damaged", "lost_hold")]
        counts += [sum(r["status"] == k for r in actions) for k in ("invalid", "ik")]
        n = len(scores)
        cells = " | ".join(f"{k}（{k/n:.2%}）" for k in counts)
        lines.append(f"| {name} {len(group)} 件 | {n} | {cells} |")
    lines += [
        "",
        "按刚体仿真。提起 5 cm，提起末及随后 2 秒始终完整离台、不碰支座且有指端接触才算拿稳。"
        "保持期失效包括短时失联或碰支座。任一指末节法向力连续 3 个 60 Hz 采样点超阈值即判损。"
        "拿稳且未损伤为无损拿稳。各列可重叠，无效动作和腕位不可达均计入分母。",
        "",
        f"旧 action-A 的朝向单位错误已修正。所有成绩均从本轮五指逐帧记录复核。完整回答、摆放、轨迹和结果在 5090 的 {ROOT}。",
    ]
    text = "\n".join(lines) + "\n"
    (ROOT / "summary.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


def run(check_only=False):
    print(D.P.require_5090(), flush=True)
    os.environ["FRONTEND_HOLDOUT"] = "1"
    batches, stamp = prepare()
    protocol = lift_trace.protocol_path(
        ROOT,
        stamp,
        "files",
        {
            "action_b.py": "4bafdcfe3006002a923c267f73f9ba6e9339e55844dc0cf5ccb53a5e2872f6ee",
        },
    )
    objects = stamp["objects"]
    pending = {oid: b for oid, b in batches.items() if verify(oid, objects[oid]) is None}
    print("98 件核对通过，测试集 39 件 936 个摆放，待执行", len(pending), "件", flush=True)
    if check_only:
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    if not protocol.exists():
        save(protocol, stamp)
    if pending:
        flags = A.client_flags()
        scene.build()
        scene.build_platform()
        for oid, b in pending.items():
            save(ROOT / oid / "observations.json", b["obs"])
        free = torch.cuda.mem_get_info(0)[0] / 2**30
        workers = min(len(pending), 8, max(1, int((free - 3) / 3.5)))
        requests = int(os.getenv("ACTION_B_REQUESTS", "9"))
        print(f"② Astra 并发 {requests}，仿真最多并行 {workers} 件，每件 {N} 个环境", flush=True)
        with ThreadPoolExecutor(requests) as vision, ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as sims:
            schedule(pending, objects, flags, vision, sims, requests)
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["run", "check-inputs", "report"])
    cmd = parser.parse_args().cmd
    if cmd == "report":
        report()
    else:
        run(check_only=cmd == "check-inputs")
