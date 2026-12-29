"""非常光滑的留出物体，两组连续施力配对首抓。"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from risk_mvp.frontend import hundred as A, hundred_b as B, floor_b as F
from risk_mvp.frontend import dataset100 as D, censor_k as K, need_force as N

OUT = Path("outputs/risk_mvp/floor_C")
CAL = Path("tmp-floor-B-results/floor_B/calibration.json")
SOURCE = B.SOURCE
POLICY = SOURCE / "frozen.py.txt"
ARMS = ("fixed", "adjusted")


def protocol():
    grades = F.load_grades()
    model = K.read(CAL)
    ids = [o for o in B.groups()["test"] if grades[o] == 1]
    alpha = model["alpha"]["1"]
    k = model["k"]
    if (
        len(ids) != 12
        or grades != K.read(CAL.parent / "inputs.json")["roughness"]
        or any(model["objects"][o]["alpha"] != alpha for o in ids)
        or {n: round(v, 4) for n, v in k.items()} != K.read(SOURCE / "need.json")["k"]
        or N.MU_NOM != model["mu_nom"]
        or A.FB.MU_HAT != 0.5
    ):
        raise ValueError("分组、校准或控制参数不符")
    base = K.read(SOURCE / "protocol.json")
    if K.digest(D.TABLE) != base["table"] or K.digest(D.SPLIT) != base["split"]:
        raise ValueError("百件清单或划分变动")
    for path, digest in base["files"].items():
        if K.digest(path) != digest:
            raise ValueError(f"依赖变动 {path}")
    for path, digest in K.read(SOURCE / "force.json").items():
        if K.digest(SOURCE / path) != digest:
            raise ValueError(f"力控输入变动 {path}")
    if A.H.file_md5(POLICY) != K.read(SOURCE / "pose.json")["md5"]:
        raise ValueError("冻结策略变动")
    return dict(
        ids=ids,
        seed=A.SEEDS["test"],
        alpha=alpha,
        script=K.digest(__file__),
        policy=K.digest(POLICY),
        calibration=K.digest(CAL),
        force=K.digest(SOURCE / "force.json"),
        fixed=k,
        adjusted={n: v * alpha for n, v in k.items()},
    )


def worker(arm, p):
    if os.getenv("FRONTEND_HOLDOUT") != "1":
        raise SystemExit("使用 run 入口")
    ids = p["ids"]
    items = D.catalog()
    items = {o: items[o] for o in ids}
    out = OUT / arm
    policy = OUT / "frozen.py"
    if K.digest(policy) != p["policy"] or K.read(OUT / "protocol.json") != p:
        raise ValueError("冻结参数不一致")
    run_full(items, "test", p["seed"], p[arm], policy, out)


def run_full(items, split, seed, k, policy, out, *, angular=False, trace=False, match_hand_to_object=False):
    """复用百件 Full 首抓执行逻辑，每批独立进程。"""
    argv = [
        "eval_stages.py",
        "run",
        "--policy",
        str(policy),
        "--split",
        split,
        "--seed",
        str(seed),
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
    if trace:
        argv.append("--trace")
    with D.scene_assets(D.OUT, items, angular=angular, match_hand_to_object=match_hand_to_object):
        A.H.SPLITS[split] = tuple(items)
        A.C.install_sustained()
        picker = A.PS.Picker(A.H.load_policy(policy), "best")
        loop = N.need_loop({"k": k})
        with (
            patch.object(A.H, "MAX_ATTEMPTS", 1),
            patch.object(A.H, "load_policy", return_value=picker),
            patch.object(A.H, "layouts", D.layouts(A.H.layouts, items)),
            patch.object(A.FB, "belief_quantile", A.R.with_margin),
            patch.object(A.FB, "FBLoop", loop),
            patch.object(sys, "argv", argv),
        ):
            A.eval_stages.main()
        K.save(out / "picks.json", picker.log)


def read_arm(arm, p):
    return read_full(OUT / arm, p["ids"], p["seed"], p[arm])


def read_full(folder, ids, seed, k):
    rows = A.read_run(folder, ids, seed, True, POLICY)
    data = K.read(folder / "results.json")
    props = K.read(SOURCE / "translator.json")
    if (
        data["hold"] != "moduleB_fb_q"
        or data["astra_props"] != {o: props[o] for o in ids}
        or len(K.read(folder / "picks.json")) != len(rows)
    ):
        raise ValueError("力控模式、损伤先验或选姿日志异常")
    items = D.catalog()
    for r in rows:
        o = r["object"]
        t = r["attempts"][0]
        fm = t["force_module"]
        expected = N.need_N(k[str(len(t["plan"]["press"]))], props[o]["mass_kg"])
        if (
            abs(r["mu"] - items[o]["mu"]) > 0.00051
            or abs(fm["need_N"] - expected) > 0.00051
            or abs(fm["q_lo_N"] - min(expected, fm["q_hi_N"])) > 0.0011
            or fm["slip_tightens"]
        ):
            raise ValueError(f"{folder} {o} {r['layout']} 施力异常")
    return rows


def pairs(left, right):
    A.check_match(left, right)
    rows = []
    for a, b in zip(left, right, strict=True):
        row = dict(object=a["object"], layout=a["layout"])
        for key, r in zip(ARMS, (a, b)):
            fm = r["attempts"][0]["force_module"]
            if "cap_N" in row and fm["q_hi_N"] != row["cap_N"]:
                raise ValueError("损伤上限不一致")
            row["cap_N"] = fm["q_hi_N"]
            row.update(
                {
                    key: r["first"],
                    key + "_need_N": fm["need_N"],
                    key + "_floor_N": fm["q_lo_N"],
                    key + "_capped": fm["over_cap"],
                    key + "_fail": fm["solve_fail"],
                }
            )
        row["raised"] = row["adjusted_floor_N"] > row["fixed_floor_N"]
        rows.append(row)
    return rows


def stats(rows):
    result = dict(
        n=len(rows),
        raised=sum(r["raised"] for r in rows),
        saved=sum(r["fixed"] != "held" and r["adjusted"] == "held" for r in rows),
        regressed=sum(r["fixed"] == "held" and r["adjusted"] != "held" for r in rows),
        new_damage=sum(r["fixed"] != "broke" and r["adjusted"] == "broke" for r in rows),
    )
    for key in ARMS:
        c = Counter(r[key] for r in rows)
        result[key] = dict(
            held=c["held"],
            broke=c["broke"],
            lost=c["lost_lift"] + c["lost_hold"],
            capped=sum(r[key + "_capped"] for r in rows),
            fail=sum(r[key + "_fail"] for r in rows),
            outcomes=dict(c),
        )
    return result


def report(p):
    rows = pairs(*(read_arm(arm, p) for arm in ARMS))
    names = D.catalog()
    groups = {"all": stats(rows)}
    for o in p["ids"]:
        groups[o] = stats([r for r in rows if r["object"] == o])
    K.save(OUT / "metrics.json", groups)
    with (OUT / "pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"粗糙度一级，修正系数 {p['alpha']:.6f}。每项按原始/修正排列。", "物体 摆放数 拿稳 提起或保持掉落 压坏 超上限 求解失败 下限提高 挽回 退步 新增损伤"]
    for o, g in groups.items():
        name = "合计" if o == "all" else names[o]["name"]
        values = " ".join(
            f"{g['fixed'][k]}/{g['adjusted'][k]}" for k in ("held", "lost", "broke", "capped", "fail")
        )
        lines.append(
            f"{name} {g['n']} {values} {g['raised']} {g['saved']} {g['regressed']} {g['new_damage']}"
        )
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run(p):
    OUT.mkdir(parents=True, exist_ok=True)
    K.freeze(OUT / "protocol.json", p)
    ready = K.read(SOURCE / "prepare.json")
    for o in p["ids"]:
        if K.digest(D.mesh_path(D.OUT, o)) != ready[o]["mesh"]:
            raise ValueError(f"{o} 与百件实验网格不同")
    shutil.copyfile(POLICY, OUT / "frozen.py")
    failed = []
    for arm in ARMS:
        folder = OUT / arm
        folder.mkdir(exist_ok=True)
        done = folder / "done.txt"
        if not done.exists():
            print("开始", arm, flush=True)
            with (folder / "run.log").open("a") as log:
                proc = subprocess.run(
                    [sys.executable, "-u", "-m", "risk_mvp.frontend.floor_c", arm],
                    env=dict(os.environ, FRONTEND_HOLDOUT="1"),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode:
                failed.append(arm)
                continue
        read_arm(arm, p)
        done.write_text("ok\n")
    if failed:
        raise SystemExit(f"未完成 {failed}，查看对应 run.log")
    report(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report", *ARMS])
    cmd = parser.parse_args().command
    A.P.require_5090()
    params = protocol()
    if cmd == "run":
        run(params)
    elif cmd == "report":
        if K.read(OUT / "protocol.json") != params:
            raise ValueError("协议不符")
        report(params)
    else:
        worker(cmd, params)
