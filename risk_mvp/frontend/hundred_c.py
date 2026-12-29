"""GentleDexGrasp 测试组首抓。直接复用 contact-B 的四件，补齐其余 25 件。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from risk_mvp.frontend import contact_b as T, dataset100 as D, floor_c as F, hundred_b as B, censor_k as K

OUT = Path("outputs/risk_mvp/hundred_C")
SAVED = Path("tmp-contact-B-results/contact_B")
REUSE = tuple(T.C.GROUPS["test"])


def protocol():
    ids = B.groups()["test"]
    if (
        len(set(ids)) != 29
        or not set(REUSE).issubset(ids)
        or len(REUSE) != 4
        or not set(B.COOKIES).issubset(ids)
    ):
        raise ValueError("测试物体划分不符")
    base = K.read(SAVED / "protocol.json")
    expected = T.C.protocol()
    for key in ("groups", "items", "seeds", "policy", "k", "table", "split", "force", "stand", "files"):
        if expected[key] != base[key]:
            raise ValueError(f"contact-B 和当前设置不同 {key}")
    if (
        base["angular"]
        or base["hand_mu"] != D.HAND_MU
        or D.HAND_MU != 1.0
        or base["script"] != K.digest(T.__file__)
    ):
        raise ValueError("contact-B 的摩擦设置或版本不符")
    catalog = D.catalog()
    props = K.read(F.SOURCE / "translator.json")
    prepared = K.read(F.SOURCE / "prepare.json")
    for o in ids:
        if props[o]["mass_kg"] != catalog[o]["mass_kg"] or not prepared[o]["stable"]:
            raise ValueError(f"{o} 质量或原始网格异常")
    return dict(
        ids=ids,
        reuse=list(REUSE),
        seed=base["seeds"]["test"],
        k=base["k"],
        source=K.digest(SAVED / "protocol.json"),
        engine=base["baseline"]["engine"],
        script=K.digest(__file__),
        hand_mu=D.HAND_MU,
        angular=False,
        policy=base["policy"],
        table=base["table"],
        supports=B.SUPPORTS,
        meshes={o: prepared[o]["mesh"] for o in ids},
        results={o: K.digest(SAVED / o / "results.json") for o in REUSE},
    )


def read_object(o, p):
    folder = (SAVED if o in REUSE else OUT) / o
    rows = F.read_full(folder, [o], p["seed"], p["k"])
    lo, hi = D.catalog()[o]["damage_N"]
    if any(not lo <= r["attempts"][0]["threshold_N"] <= hi for r in rows):
        raise ValueError(f"{o} 损伤阈值超出当前清单")
    return rows


def check_cookie(sc):
    h = D.phone15.SUPPORTS["ph_crisps"]
    if sc.info.get("stand") != dict(box=True, lift=h, posts=[(0.0, 0.0, h, h / 2)]) or len(sc.stand) != 1:
        raise ValueError("饼干未使用与薯片相同的固定方块")


def worker(ids, p):
    if os.getenv("FRONTEND_HOLDOUT") != "1" or not set(ids) <= set(p["ids"]) - set(REUSE):
        raise SystemExit("只允许补跑指定测试物体")
    import genesis as gs
    from risk_mvp import scene

    if str(gs.__version__) != p["engine"] or K.digest(OUT / "frozen.py") != p["policy"]:
        raise ValueError("Genesis 版本或冻结抓姿不符")
    catalog = D.catalog()
    assets = Path("ur7e_xhand_sim/generated").resolve()
    robot = (assets / "ur7e_xhand.urdf", K.read(assets / "tactile_layout.json"))
    original = T.C.A.H.evaluate_object

    def evaluate(oid, policy, lays, runner, seed, log=print):
        T.check_scene(runner.sc, catalog[oid]["mu"])
        if oid in B.COOKIES:
            check_cookie(runner.sc)
        return original(oid, policy, lays, runner, seed, log)

    failed = []
    # 平台与手模型已由主进程生成，避免并行写入。方块仅在本任务内安装。
    with (
        patch.object(scene, "build", return_value=robot),
        patch.object(scene, "build_platform", return_value=(assets / "platform.urdf", None)),
        patch.dict(D.phone15.SUPPORTS, B.SUPPORTS),
        patch.object(T.C.A.H, "evaluate_object", evaluate),
    ):
        for o in ids:
            folder = OUT / o
            folder.mkdir(exist_ok=True)
            try:
                if not (folder / "results.json").exists():
                    F.run_full(
                        {o: catalog[o]},
                        "test",
                        p["seed"],
                        p["k"],
                        OUT / "frozen.py",
                        folder,
                        angular=False,
                        trace=True,
                        match_hand_to_object=False,
                    )
                rows = read_object(o, p)
                if not (folder / "signals.npz").exists():
                    D.phone15.cmd_signals(SimpleNamespace(run=folder))
                (folder / "done.txt").write_text("ok\n")
                print(o, K.stats(rows)["held"], "/24", flush=True)
            except Exception:
                import traceback

                traceback.print_exc()
                failed.append(o)
    if failed:
        raise SystemExit(f"未完成 {failed}")


def report(p):
    items = D.catalog()
    records = {o: read_object(o, p) for o in p["ids"]}
    totals = K.stats([r for group in records.values() for r in group])
    if totals["n"] != 696 or totals["held"] + totals["dropped"] + totals["broke"] + totals["missed"] != 696:
        raise ValueError("首抓结果不完整或有中止")
    metrics = {o: K.stats(rr) for o, rr in records.items()}
    lines = [
        "# GentleDexGrasp 百件库测试组 · hundred-C",
        "",
        f"首抓拿稳 **{totals['held']}/696（{totals['held_pct']:.2f}%）**，压坏 {totals['broke']}（{totals['broke_pct']:.2f}%），"
        f"掉落 {totals['dropped']}（{totals['dropped_pct']:.2f}%），没抓到 {totals['missed']}（{totals['missed_pct']:.2f}%）。",
        "",
        "29 件各 24 次，复用 contact-B 的 96 次，新增 600 次。排除电脑摄像头，大小饼干使用 5 cm 方块，软体按刚体仿真。",
        "手部 μ=1，保留物体参数。关闭抗扭、滚动和滑移加力。冻结抓姿与损伤预测，沿用固定 k 和 10% 控制余量。",
        "掉落包含合拢失联、提起失稳、保持失稳和未达到抬升高度。",
        "",
        "| 物体 | 来源 | 拿稳/24 | 成功率 | 压坏 | 掉落 | 没抓到 | 提起失稳 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for o, m in metrics.items():
        name = items[o]["name"] + ("（软体按刚体）" if items[o]["model"] == "fem" else "")
        lines.append(
            f"| {name} | {'复用' if o in REUSE else '本轮'} | {m['held']} | {m['held_pct']:.2f}% | "
            f"{m['broke']} | {m['dropped']} | {m['missed']} | {m['lost_lift']} |"
        )
    lines.extend(["", f"5090 本地结果存于 `{OUT}`。复用部分见 `{SAVED}`。"])
    K.save(OUT / "metrics.json", dict(test=totals, objects=metrics))
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[2])


def batches(pending, jobs):
    # 先看大小饼干，其余参考上次耗时，把最慢的物体分配给预计最早空闲的进程。
    timing = K.read(F.SOURCE / "eval/full_test/results.json")["seconds_per_object"]
    queues = [[] for _ in range(min(jobs, len(pending)))]
    cost = [0.0] * len(queues)
    for o in sorted(pending, key=lambda o: (o not in B.COOKIES, -timing[o])):
        i = cost.index(min(cost))
        queues[i].append(o)
        cost[i] += timing[o]
    return queues


def run(p, jobs):
    from risk_mvp import scene

    OUT.mkdir(parents=True, exist_ok=True)
    K.freeze(OUT / "protocol.json", p)
    pending = []
    for o in p["ids"]:
        if o in REUSE or (OUT / o / "done.txt").exists():
            read_object(o, p)
        else:
            if K.digest(D.mesh_path(D.OUT, o)) != p["meshes"][o]:
                raise ValueError(f"{o} 网格异常")
            pending.append(o)
    print(f"复用 {len(REUSE)} 件，本次待运行 {len(pending)} 件", flush=True)
    if pending:
        shutil.copyfile(F.POLICY, OUT / "frozen.py")
        scene.build()
        scene.build_platform()
        workers = []
        for i, ids in enumerate(batches(pending, jobs)):
            print("并行批次", i, ids, flush=True)
            with (OUT / f"worker_{i}.log").open("a") as log:
                workers.append(
                    subprocess.Popen(
                        [sys.executable, "-u", "-m", "risk_mvp.frontend.hundred_c", "worker", *ids],
                        env=dict(os.environ, FRONTEND_HOLDOUT="1"),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        failed = [i for i, proc in enumerate(workers) if proc.wait()]
        if failed:
            raise SystemExit(f"未完成批次 {failed}，查看 worker 日志，不汇总不完整成绩")
    report(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report", "worker"])
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    D.P.require_5090()
    config = protocol()
    if args.command == "run":
        run(config, args.jobs)
    elif K.read(OUT / "protocol.json") != config:
        raise SystemExit("任务设置发生变化")
    elif args.command == "report":
        report(config)
    else:
        worker(args.ids, config)
