"""百件后续 Full。只从 A 的 70 件训练记录校准，排除摄像头，饼干使用绿色支座。"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch


from risk_mvp.frontend import hundred as A, dataset100 as D, censor_k as K, need_force as N

SOURCE = Path("tmp-hundred-results/hundred_review")
OUT = Path("outputs/risk_mvp/hundred_B")
EXCLUDED = "h_ss_webcam"
COOKIES = ("h_big_cookie", "h_small_cookie")
SUPPORTS = {o: D.phone15.SUPPORTS["ph_crisps"] for o in COOKIES}
SPLITS = ("test", "train")


def groups():
    ids = D.split()
    if EXCLUDED not in ids["test"]:
        raise ValueError("摄像头不在原留出集")
    return {**ids, "test": [o for o in ids["test"] if o != EXCLUDED]}


def calibrate(data, props, items, quantile):
    # 每件物体总权重相同，保留 A 的分位数和成功紧邻掉落的筛选规则。
    fingers = {o: d["n"] for o, d in data.items()}
    ratios = {}
    for o, d in data.items():
        mu = items[o]["mu"]
        weight = props[o]["mass_kg"] * N.G
        levels = [N.needed(lv) for lv in d["layouts"].values()]
        ratios[o] = [force * mu / weight for force in levels if force is not None]
    if not any(ratios.values()):
        raise ValueError("没有可校准的力档")
    return dict(
        quantile=quantile,
        k={str(n): round(N.factor(ratios, fingers, quantile, n), 4) for n in (2, 3)},
        counts={o: len(v) for o, v in ratios.items()},
        mu_source="mu_used",
    )


def prepare():
    A.P.require_5090()
    OUT.mkdir(exist_ok=True, parents=True)
    items = D.catalog()
    ids = groups()
    protocol = K.read(SOURCE / "protocol.json")
    for path, digest in protocol["files"].items():
        if K.digest(path) != digest:
            raise ValueError(f"A 的依赖变化：{path}")
    if K.digest(D.TABLE) != protocol["table"] or K.digest(D.SPLIT) != protocol["split"]:
        raise ValueError("原始物体参数或划分已变化")
    ready = K.read(SOURCE / "prepare.json")
    for o in ids["train"] + ids["test"]:
        if K.digest(D.mesh_path(D.OUT, o)) != ready[o]["mesh"]:
            raise ValueError(f"{o} 与 A 的网格不同")
    policy = SOURCE / "frozen.py.txt"
    if A.H.file_md5(policy) != K.read(SOURCE / "pose.json")["md5"]:
        raise ValueError("冻结策略不符")
    for f, digest in K.read(SOURCE / "force.json").items():
        if K.digest(SOURCE / f) != digest:
            raise ValueError(f"{f} 与 A 不符")
    props = K.read(SOURCE / "translator.json")
    ref = None
    for method, level in K.LEVELS.items():
        folder = SOURCE / "data" / method
        if K.read(folder / "level.json")["level"] != level:
            raise ValueError(method)
        rows = A.read_run(folder, ids["train"], A.COLLECT, True, policy)
        if any(abs(r["mu"] - items[r["object"]]["mu"]) > 0.00051 for r in rows):
            raise ValueError("原始采集摩擦不一致")
        if ref is not None:
            A.check_match(ref, rows)
        ref = rows
    data = N.load_levels(SOURCE / "data")
    if set(data) != set(ids["train"]):
        raise ValueError("校准只能使用训练集")
    need = calibrate(data, props, items, K.read(SOURCE / "need.json")["quantile"])
    K.freeze(OUT / "need.json", need)
    K.freeze(OUT / "split.json", dict(**ids, excluded=EXCLUDED))
    K.freeze(
        OUT / "protocol.json",
        dict(
            script=K.digest(__file__),
            base=protocol,
            stand=SUPPORTS,
            fixture=K.digest(D.egg_stand.BASE),
            force=K.read(SOURCE / "force.json"),
            need=K.digest(OUT / "need.json"),
        ),
    )
    shutil.copyfile(policy, OUT / "frozen.py")
    print("重新校准", need["k"], "训练物体", len(data), flush=True)


def evaluate_with_mu(original, items, trace_dir):
    def evaluate(oid, policy, lays, runner, seed, log=print):
        mu = items[oid]["mu"]
        if not all(abs(x["mu"] - mu) < 1e-9 for x in lays):
            raise ValueError("环境与控制摩擦不一致")
        runner.trace = oid in (*COOKIES, D.EGG)
        # 每批只有一个物体。两个参数在合拢与逐步分力之前一起切换，批次结束自动恢复。
        with patch.object(N, "MU_NOM", mu), patch.object(A.FB, "MU_HAT", mu), patch.object(
            A.H, "TRACE_PRE", 10000
        ):
            rows = original(oid, policy, lays, runner, seed, log)
        if runner.trace:
            with (trace_dir / f"{oid}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    ["layout", "tick", "phase", "finger", "has", "fn_N", "ft_N", "x_m", "y_m", "z_m"]
                )
                for e, t in runner.traces.items():
                    for i, phase in enumerate(t["phase"]):
                        for j, finger in enumerate(t["fingers"]):
                            w.writerow(
                                [
                                    e,
                                    i,
                                    phase,
                                    finger,
                                    int(t["has"][i, j]),
                                    t["fn"][i, j],
                                    t["ft"][i, j],
                                    *t["rel_pos"][i],
                                ]
                            )
        return rows

    return evaluate


def worker(split):
    A.P.require_5090()
    ids = groups()[split]
    if split == "test" and os.getenv("FRONTEND_HOLDOUT") != "1":
        raise SystemExit("需由任务入口启动测试")
    catalog = D.catalog()
    items = {o: catalog[o] for o in ids}
    out = OUT / "eval" / f"full_{split}"
    out.mkdir(parents=True, exist_ok=True)
    policy = OUT / "frozen.py"
    if (
        K.digest(policy) != K.digest(SOURCE / "frozen.py.txt")
        or K.digest(OUT / "need.json") != K.read(OUT / "protocol.json")["need"]
    ):
        raise ValueError("校准或策略已改变")
    argv = [
        "eval_stages.py",
        "run",
        "--policy",
        str(policy),
        "--split",
        split,
        "--seed",
        str(A.SEEDS[split]),
        "--layouts",
        "24",
        "--damage",
        "--hold",
        "moduleB_fb_q",
        "--astra",
        str(SOURCE / "translator.json"),
        "--out",
        str(out),
    ]
    with patch.dict(D.phone15.SUPPORTS, SUPPORTS), D.scene_assets(D.OUT, items):
        A.H.SPLITS[split] = tuple(ids)
        K.censor_c.install_sustained()
        picker = A.PS.Picker(A.H.load_policy(policy), "best")
        loop = N.need_loop(K.read(OUT / "need.json"))
        with (
            patch.object(A.H, "MAX_ATTEMPTS", 1),
            patch.object(A.H, "load_policy", return_value=picker),
            patch.object(A.H, "layouts", D.layouts(A.H.layouts, items)),
            patch.object(A.H, "evaluate_object", evaluate_with_mu(A.H.evaluate_object, items, out)),
            patch.object(A.FB, "belief_quantile", A.R.with_margin),
            patch.object(A.FB, "FBLoop", loop),
            patch.object(sys, "argv", argv),
        ):
            A.eval_stages.main()
        K.save(out / "picks.json", picker.log)
    paired(split)


def paired(split):
    ids = groups()[split]
    folder = OUT / "eval" / f"full_{split}"
    old = A.read_run(
        SOURCE / "eval" / f"full_{split}", D.split()[split], A.SEEDS[split], True, SOURCE / "frozen.py.txt"
    )
    old = [r for r in old if r["object"] != EXCLUDED]
    rows = A.read_run(folder, ids, A.SEEDS[split], True, OUT / "frozen.py")
    A.check_match(old, rows, plan=False)
    props = K.read(SOURCE / "translator.json")
    if K.read(folder / "results.json")["astra_props"] != {o: props[o] for o in ids}:
        raise ValueError("损伤先验已变动")
    items = D.catalog()
    need = K.read(OUT / "need.json")
    for a, b in zip(old, rows, strict=True):
        x, y = a["attempts"][0], b["attempts"][0]
        o = b["object"]
        if o not in COOKIES and x["plan"] != y["plan"]:
            raise ValueError(f"{o} 抓姿不一致")
        fm = y["force_module"]
        mu = items[o]["mu"]
        force = max(N.NEED_MIN_N, need["k"][str(len(y["plan"]["press"]))] * props[o]["mass_kg"] * N.G / mu)
        if (
            abs(b["mu"] - mu) > 0.00051
            or abs(fm["need_N"] - force) > 0.00051
            or fm["slip_tightens"]
            or fm["q_hi_N"] != x["force_module"]["q_hi_N"]
            or abs(fm["q_lo_N"] - min(force, fm["q_hi_N"])) > 0.0011
        ):
            raise ValueError(f"{o} / {b['layout']} 力控异常")
    return old, rows


def report():
    items = D.catalog()
    sets = groups()
    old, new = [], []
    for split in SPLITS:
        a, b = paired(split)
        old.extend(a)
        new.extend(b)
    ids = sets["test"] + sets["train"]
    compare = {
        **sets,
        "all": ids,
        "test_without_cookies": [o for o in sets["test"] if o not in COOKIES],
        "low_mu": [o for o in ids if items[o]["mu"] < 0.4],
        "mid_mu": [o for o in ids if 0.4 <= items[o]["mu"] < 0.6],
        "high_mu": [o for o in ids if items[o]["mu"] >= 0.6],
    }
    for split, subset in sets.items():
        for typ in ("rigid", "fem"):
            compare[split + "_" + typ] = [o for o in subset if items[o]["model"] == typ]
    compare.update({o: [o] for o in ids})
    lines = ["A 与 B 均排除摄像头，软体按刚体近似。两块饼干同时改变了支撑条件。", "组别 版本 回合数 无损拿住 压坏 掉落 没抓到 中止 超过上限"]
    table = []
    for group, subset in compare.items():
        for method, records in [("A", old), ("B", new)]:
            selected = [r for r in records if r["object"] in subset]
            s = K.stats(selected)
            table.append(
                dict(
                    group=group,
                    method=method,
                    name=items.get(group, {}).get("name", ""),
                    mu=items.get(group, {}).get("mu", ""),
                    **s,
                )
            )
            if group not in items or group in (*COOKIES, D.EGG):
                rates = " ".join(
                    f"{s[k]}({s[k+'_pct']:.2f}%)" for k in ("held", "broke", "dropped", "missed")
                )
                lines.append(f"{group} {method} {s['n']} {rates} {s['abort']} {s['over_cap']}")
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    with (OUT / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "object",
                "layout",
                "mu",
                "mu_kind",
                "A_need",
                "B_need",
                "A_floor",
                "B_floor",
                "cap",
                "A_outcome",
                "B_outcome",
            ]
        )
        with D.TABLE.open(encoding="utf-8-sig") as file:
            kinds = {r["id"]: r["mu_kind"] for r in csv.DictReader(file)}
        for a, b in zip(old, new, strict=True):
            x, y = [r["attempts"][0]["force_module"] for r in (a, b)]
            e = items[b["object"]]
            w.writerow(
                [
                    b["object"],
                    b["layout"],
                    e["mu"],
                    kinds[e["dataset_id"]],
                    x["need_N"],
                    y["need_N"],
                    x["q_lo_N"],
                    y["q_lo_N"],
                    y["q_hi_N"],
                    a["first"],
                    b["first"],
                ]
            )
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")


def run():
    prepare()
    failed = []
    for split in SPLITS:
        path = OUT / "eval" / f"full_{split}"
        path.mkdir(parents=True, exist_ok=True)
        if (path / "done.txt").exists() and (path / "results.json").exists():
            continue
        env = os.environ.copy()
        env.pop("FRONTEND_HOLDOUT", None)
        if split == "test":
            env["FRONTEND_HOLDOUT"] = "1"
        print("开始", split, flush=True)
        with (path / "run.log").open("a") as f:
            ret = subprocess.run(
                [sys.executable, "-u", "-m", "risk_mvp.frontend.hundred_b", "worker", split],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
            )
        if ret.returncode:
            failed.append(split)
        else:
            (path / "done.txt").write_text("ok\n")
    if failed:
        raise SystemExit(f"未完成 {failed}，检查 run.log")
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "worker", "report"])
    parser.add_argument("split", nargs="?", choices=SPLITS)
    args = parser.parse_args()
    if args.command == "worker":
        if not args.split:
            parser.error("缺少划分")
        worker(args.split)
    elif args.command == "run":
        run()
    else:
        report()
