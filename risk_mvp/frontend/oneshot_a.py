"""One-shot LLM Code + VLM Force。与 hundred-L 使用同一批 98 件物体和相同摆放。"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
import multiprocessing
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from risk_mvp import scene
from risk_mvp.frontend import oneshot_inputs as I, oneshot_eval as E
from risk_mvp.frontend.oneshot_inputs import L, ROOT, K, J, W, data, models


def cases():
    split = data.split()
    return [(o, L.SEEDS[group]) for group in ("test", "train") for o in split[group]]


def reference(oid):
    return L.ROOT / "parts/eval" / oid / "results.json"


def prepare():
    import genesis as gs

    if not shutil.which("bwrap") or os.getenv("FRONTEND_HOLDOUT") != "1":
        raise SystemExit("请从 run_oneshot_a.sh 启动，需要与 K 相同的 bwrap 环境")
    protocol = K.read(L.ROOT / "protocol.json")
    if (
        protocol["split"] != K.digest(data.SPLIT)
        or protocol["table"] != K.digest(L.D.TABLE)
        or protocol["attempts"] != 1
        or protocol["seeds"] != L.SEEDS
        or protocol["centered"] != sorted(data.CENTERED)
        or L.N != 24
    ):
        raise ValueError("与 hundred-L 的评测设置不一致")
    ids = data.catalog()
    ready = K.read(L.ROOT / "prepare.json")
    for oid, seed in cases():
        if K.digest(L.D.mesh_path(L.SOURCE, oid)) != ready[oid]["mesh"]:
            raise ValueError(f"{oid} 网格与 L 不同")
        if not (reference(oid).is_file() and L.plan_path(oid, seed).is_file()):
            raise FileNotFoundError(f"{oid} 缺少 L 的原计划或执行记录，不补跑")
    objects, hashes, images = I.views(ids)
    files = [
        __file__,
        I.__file__,
        E.__file__,
        I.PROMPT,
        I.LAUNCH,
        "risk_mvp/frontend/oneshot_pose.py",
        "risk_mvp/astra_model.py",
        "risk_mvp/codex_agent.sh",
        L.monitor.__file__,
        L.H.__file__,
        L.A.FB.__file__,
        E.GE.__file__,
        scene.__file__,
        "risk_mvp/force_ctrl.py",
        "risk_mvp/damage.py",
        *[Path("risk_mvp") / p for p in I.API],
        *Path("configs/v1/demos").glob("cuboid_*.json"),
    ]
    (ROOT / "private").mkdir(parents=True, exist_ok=True)
    K.freeze(
        ROOT / "protocol.json",
        dict(
            reference=K.digest(L.ROOT / "protocol.json"),
            engine=str(gs.__version__),
            files={Path(p).name: K.digest(p) for p in files},
            objects=objects,
            photos=hashes,
            code=[models.POSE_E_MODEL, models.POSE_E_EFFORT],
            vision=[models.MODEL, models.EFFORT],
            prompt=I.FORCE_PROMPT,
            attempts=1,
            seeds=L.SEEDS,
        ),
    )
    return objects, images


def inputs(oid, seed):
    raw = K.read(ROOT / "plans" / f"{oid}.json")
    force = I.validate_force(K.read(ROOT / "forces" / f"{oid}.json"))
    if len(raw["rows"]) != L.N or raw["observed"] != K.read(L.plan_path(oid, seed))["observed"]:
        raise ValueError(f"{oid} 抓姿与原观测不匹配")
    plans = []
    for entry in raw["rows"]:
        p = entry["plan"]
        plans.append(None if p is None else dict(p, forces=I.targets(p["press"], force)))
    return raw["observed"], plans


def part(oid):
    return ROOT / "parts" / oid


def execute(oid, seed):
    observed, plans = inputs(oid, seed)
    rows = E.simulate(oid, seed, part(oid), observed, plans)
    J.save(
        part(oid) / "results.json",
        dict(seed=seed, code=K.digest(I.POLICY), inputs=W.digest([observed, plans]), records=rows),
    )


def paired(oid, seed):
    observed, plans = inputs(oid, seed)
    new, old = K.read(part(oid) / "results.json"), K.read(reference(oid))
    if (
        new["seed"] != seed
        or old["seed"] != seed
        or new["code"] != K.digest(I.POLICY)
        or new["inputs"] != W.digest([observed, plans])
    ):
        raise ValueError(f"{oid} 策略、力值或摆放已变化")
    for i, (a, b, p) in enumerate(zip(old["records"], new["records"], plans, strict=True)):
        if (
            a["object"] != oid
            or a["layout"] != i
            or any(a[k] != b[k] for k in ("object", "layout", "yaw_deg", "mass_factor", "mu"))
        ):
            raise ValueError(f"{oid} 第 {i} 个摆放不匹配")
        if p is None:
            if b["first"] != "invalid_plan" or b["attempts"] or b["hold_check"]:
                raise ValueError(f"{oid} 无效计划计分错误")
            continue
        (att,) = b["attempts"]
        if (
            att["threshold_N"] != a["attempts"][0]["threshold_N"]
            or att["forces_used"] != p["forces"]
            or b["hold_check"]["frames"] != 120
            or b["hold_check"]["hz"] != 60
            or att["broke"] != (b["first"] == "broke")
        ):
            raise ValueError(f"{oid} 施力、判损或保持记录不一致")
    return new["records"], old["records"]


def metrics(rows):
    ok = [r for r in rows if r["first"] != "broke" and (r["hold_check"] or {}).get("held")]
    damage = sum(r["first"] == "broke" for r in rows)
    invalid = sum(r["first"] == "invalid_plan" for r in rows)
    n = len(rows)
    return dict(
        n=n,
        held=len(ok),
        damage=damage,
        fail=n - len(ok) - damage,
        invalid=invalid,
        rate=100 * len(ok) / n,
        damage_rate=100 * damage / n,
        force=float(np.mean([r["mean_hold_N"] for r in ok])) if ok else None,
    )


def report():
    if K.digest(I.POLICY) != K.read(ROOT / "frozen.json")["sha256"]:
        raise ValueError("冻结程序已变化")
    pairs = {oid: paired(oid, seed) for oid, seed in cases()}
    seen = set(K.read(data.SPLIT)["test_seen_in_hundred_a_train"])
    groups = data.split()
    scores = {}
    for label, ids in [
        ("测试", groups["test"]),
        ("训练新摆放", groups["train"]),
        ("全部", list(pairs)),
        ("测试中未参与早期训练", [o for o in groups["test"] if o not in seen]),
    ]:
        scores[label] = [metrics([r for o in ids for r in pairs[o][i]]) for i in (0, 1)]
    J.save(ROOT / "metrics.json", dict(groups=scores, objects={o: metrics(v[0]) for o, v in pairs.items()}))
    lines = [
        "# One-shot LLM Code + VLM Force · 无损首抓",
        "",
        f"抓姿程序只生成一次，冻结版本 `{K.digest(I.POLICY)[:12]}`。每件一次视觉预测，24 个摆放复用同一组逐指力。",
        "XHand，软体按刚体仿真。与 hundred-L 同一批测量、摆放和判损阈值。每个摆放只算首抓，无效计划也在分母内。",
        "成功要求完整离台、持续指端接触 2 秒且未损伤。其他失败含无效计划，不能全部算作掉落。力为成功回合保持阶段施力指的平均实测法向力。",
        "",
        "| 分组 | 回合 | 无损拿稳 | 损伤 | 其他失败 | 其中无效计划 | 力 N | L 无损率 | L 损伤率 | L 力 N |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, (m, old) in scores.items():
        force, old_force = ["—" if v["force"] is None else f"{v['force']:.3f}" for v in (m, old)]
        lines.append(
            f"| {group} | {m['n']} | {m['held']} ({m['rate']:.2f}%) | {m['damage']} "
            f"({m['damage_rate']:.2f}%) | {m['fail']} | {m['invalid']} | {force} | {old['rate']:.2f}% | {old['damage_rate']:.2f}% | {old_force} |"
        )
    avg = (scores["测试"][0]["rate"] + scores["训练新摆放"][0]["rate"]) / 2
    test, ref = scores["测试"]
    lines.extend(
        [
            "",
            f"两组成功率等权平均 {avg:.2f}%。全部一行按回合数加权。",
            f"测试组相比 L，无损率变化 {test['rate']-ref['rate']:+.2f} 个百分点，损伤率变化 "
            f"{test['damage_rate']-ref['damage_rate']:+.2f} 个百分点。",
            "39 件测试物体都参加过早期评测，其中 11 件还参加过早期训练。",
            f"5090 完整记录在 `{ROOT}`。",
        ]
    )
    text = "\n".join(lines) + "\n"
    (ROOT / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def run():
    print(L.A.P.require_5090(), flush=True)
    objects, images = prepare()
    pending = []
    for oid, seed in cases():
        if (part(oid) / "results.json").exists():
            paired(oid, seed)
        else:
            pending.append((oid, seed))
    if not pending:
        return report()
    free = torch.cuda.mem_get_info(0)[0] / 2**30
    cores = len(os.sched_getaffinity(0))
    gpu = min(int(os.getenv("OS_GPU", "8")), max(1, int((free - 3) / 3.5)), max(1, cores // 2))
    cpu = min(int(os.getenv("OS_CPU", "12")), max(1, cores - gpu - 2))
    vlm = int(os.getenv("OS_VLM", "4"))
    print(f"剩余 {len(pending)} 件，选姿 {cpu}，仿真 {gpu}，视觉 {vlm} 路", flush=True)
    need = [o for o, _ in pending if not (ROOT / "forces" / f"{o}.json").exists()]
    flags = I.V.S.codex_flags("codex") if need else set()
    if need and (
        not {"--output-schema", "--output-last-message", "--sandbox"} <= flags
        or not flags.intersection({"--image", "-i"})
        or not flags.intersection({"--model", "-m"})
        or not flags.intersection({"--config", "-c"})
    ):
        raise RuntimeError("视觉客户端缺少结构化输出或只读模式")
    ctx = multiprocessing.get_context("spawn")
    with ThreadPoolExecutor(vlm) as models_pool:
        coding = models_pool.submit(I.generate)
        # 第一件就是正式请求。若客户端无法工作，不把整批排入队列。
        if need:
            first = need[0]
            I.force(first, objects[first], images[first], flags)
        print("已冻结通用程序", coding.result(), flush=True)
        # 用首件的正式输入启动隔离进程；环境错误时不消耗余下视觉调用。
        I.plan(*pending[0])
        scene.build()
        scene.build_platform()
        with ProcessPoolExecutor(cpu, mp_context=ctx) as poses, ProcessPoolExecutor(
            gpu, mp_context=ctx
        ) as sims:
            tasks = {}
            failed = set()
            ready = {o: 0 for o, _ in pending}
            done = len(objects) - len(pending)
            for oid, seed in pending:
                tasks[poses.submit(I.plan, oid, seed)] = (oid, seed, "选姿")
                tasks[models_pool.submit(I.force, oid, objects[oid], images[oid], flags)] = (oid, seed, "视觉")
            while tasks:
                for task in wait(tasks, return_when=FIRST_COMPLETED).done:
                    oid, seed, kind = tasks.pop(task)
                    try:
                        task.result()
                    except Exception as exc:
                        failed.add(oid)
                        print(kind, oid, "失败", repr(exc), flush=True)
                        continue
                    if kind == "仿真":
                        done += 1
                        print(f"已完成 {done}/{len(objects)} 物体，{done*L.N} 次首抓", oid, flush=True)
                    else:
                        ready[oid] += 1
                        if ready[oid] == 2:
                            tasks[sims.submit(execute, oid, seed)] = (oid, seed, "仿真")
            if failed:
                raise SystemExit(f"未完成 {sorted(failed)}，已保存其余物体，不汇总残缺结果")
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["run", "report"])
    if parser.parse_args().cmd == "run":
        raise SystemExit("旧版 oneshot-A 已暂停，仅可回读旧结果")
    else:
        report()
