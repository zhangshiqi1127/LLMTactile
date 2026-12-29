"""旧百件高频提起失稳样本，按最新参数重跑，两组仅改变指尖抗扭与滚动摩擦。"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from collections import Counter
from unittest.mock import patch

import numpy as np

from risk_mvp.frontend import dataset100 as D, floor_c as F, hundred as A, hundred_b as B, censor_k as K

OUT = Path("outputs/risk_mvp/contact_A")
ARMS = ("off", "on")
GROUPS = {
    "test": ["h_clear_water_bottle_full", "h_clear_water_bottle_half", "h_charger", D.EGG],
    "train": ["ph_bulb", "ph_aluminum_beverage_can", "h_folding_umbrella", "ph_pear"],
}


def protocol():
    items = D.catalog()
    groups = B.groups()
    props = K.read(F.SOURCE / "translator.json")
    meshes = K.read(F.SOURCE / "prepare.json")
    if A.H.file_md5(F.POLICY) != K.read(F.SOURCE / "pose.json")["md5"]:
        raise ValueError("冻结抓姿不符")
    for name, digest in K.read(F.SOURCE / "force.json").items():
        if K.digest(F.SOURCE / name) != digest:
            raise ValueError(name)
    settings = {r["id"]: r["settings"] for r in K.read(D.TABLE.parent / "manifest.json")["objects"]}
    selected = {}
    for split, ids in GROUPS.items():
        if not set(ids) <= set(groups[split]):
            raise ValueError(split)
        for o in ids:
            e = items[o]
            if props[o]["mass_kg"] != e["mass_kg"]:
                raise ValueError(f"{o} 质量改变，不能复用冻结先验")
            selected[o] = dict(
                name=e["name"],
                mu=e["mu"],
                damage_N=e["damage_N"],
                mass_kg=e["mass_kg"],
                mesh=meshes[o]["mesh"],
                settings=K.digest(settings[e["dataset_id"]]),
            )
    files = [
        __file__,
        D.__file__,
        F.__file__,
        A.__file__,
        A.FB.__file__,
        F.N.__file__,
        A.R.__file__,
        A.PS.__file__,
        "risk_mvp/scene.py",
        *A.H.LOCKED,
    ]
    return dict(
        groups=GROUPS,
        items=selected,
        seeds=A.SEEDS,
        policy=K.digest(F.POLICY),
        k=K.read(F.SOURCE / "need.json")["k"],
        table=K.digest(D.TABLE),
        split=K.digest(D.SPLIT),
        force=K.digest(F.SOURCE / "force.json"),
        stand=K.digest(D.egg_stand.BASE),
        files={Path(f).name: K.digest(f) for f in files},
        torsional_m=D.TORSIONAL_M,
        rolling_m=D.ROLLING_M,
    )


def worker(split, arm, p):
    if split == "test" and os.getenv("FRONTEND_HOLDOUT") != "1":
        raise SystemExit("使用 run 入口")
    import genesis as gs

    folder = OUT / split / arm
    enabled = arm == "on"
    items = D.catalog()
    subset = {o: items[o] for o in GROUPS[split]}
    policy = OUT / "frozen.py"
    if K.read(OUT / "protocol.json") != p or K.digest(policy) != p["policy"]:
        raise ValueError("版本不符")
    original = A.H.evaluate_object
    checked = {}

    def evaluate(oid, policy, lays, runner, seed, log=print):
        cfg = runner.sc.scene.rigid_solver.rigid_config
        if (bool(cfg.enable_torsional_friction), bool(cfg.enable_rolling_friction)) != (enabled, enabled):
            raise ValueError("接触开关未生效")
        if any(l["mu"] != subset[oid]["mu"] for l in lays):
            raise ValueError("滑动摩擦不符")
        checked[oid] = dict(angular=enabled, mu=subset[oid]["mu"])
        return original(oid, policy, lays, runner, seed, log)

    with patch.object(A.H, "evaluate_object", evaluate):
        # 已定义的 contact-A 两组都沿用手端跟随物体的设置，避免引入第二个变量。
        F.run_full(
            subset,
            split,
            p["seeds"][split],
            p["k"],
            policy,
            folder,
            angular=enabled,
            trace=True,
            match_hand_to_object=True,
        )
    D.phone15.cmd_signals(SimpleNamespace(run=folder))
    K.save(folder / "contact.json", dict(engine=str(gs.__version__), objects=checked))


def read_batch(split, arm, p):
    folder = OUT / split / arm
    ids = GROUPS[split]
    rows = F.read_full(folder, ids, p["seeds"][split], p["k"])
    check = K.read(folder / "contact.json")
    if check["objects"] != {o: dict(angular=arm == "on", mu=p["items"][o]["mu"]) for o in ids}:
        raise ValueError("接触记录不完整")
    with np.load(folder / "signals.npz", allow_pickle=False) as a:
        if sorted(zip(a["object"], a["layout"], a["final"])) != sorted(
            (r["object"], r["layout"], r["first"]) for r in rows
        ):
            raise ValueError("轨迹与首抓结果不匹配")
    for r in rows:
        lo, hi = p["items"][r["object"]]["damage_N"]
        if not lo <= r["attempts"][0]["threshold_N"] <= hi:
            raise ValueError("损伤区间不符")
    return rows


def compare(left, right, split):
    A.check_match(left, right)
    rows = []
    for a, b in zip(left, right, strict=True):
        x, y = [r["attempts"][0]["force_module"] for r in (a, b)]
        if any(x[k] != y[k] for k in ("need_N", "q_lo_N", "q_hi_N")):
            raise ValueError("施力边界变化")
        row = dict(
            split=split,
            object=a["object"],
            layout=a["layout"],
            mu=a["mu"],
            floor_N=x["q_lo_N"],
            cap_N=x["q_hi_N"],
        )
        for arm, r in zip(ARMS, (a, b)):
            t = r["attempts"][0]
            row.update(
                {
                    arm: r["first"],
                    arm + "_first_loss": (t["first_loss"] or [None])[0],
                    arm + "_lift_m": t["lift_m"],
                    arm + "_solve_fail": t["force_module"]["solve_fail"],
                }
            )
        rows.append(row)
    return rows


def stats(rows):
    result = dict(
        n=len(rows),
        saved=sum(r["off"] != "held" and r["on"] == "held" for r in rows),
        regressed=sum(r["off"] == "held" and r["on"] != "held" for r in rows),
        new_damage=sum(r["off"] != "broke" and r["on"] == "broke" for r in rows),
    )
    for arm in ARMS:
        c = Counter(r[arm] for r in rows)
        result[arm] = dict(
            held=c["held"],
            held_pct=100 * c["held"] / len(rows),
            lost_lift=c["lost_lift"],
            lost_hold=c["lost_hold"],
            broke=c["broke"],
            outcomes=dict(c),
        )
        result[arm]["solve_fail"] = sum(r[arm + "_solve_fail"] for r in rows)
    result["delta_pp"] = round(100 * (result["saved"] - result["regressed"]) / len(rows), 3)
    return result


def report(p):
    rows = []
    for split in GROUPS:
        rows.extend(compare(*(read_batch(split, arm, p) for arm in ARMS), split))
    if len({K.read(OUT / s / a / "contact.json")["engine"] for s in GROUPS for a in ARMS}) != 1:
        raise ValueError("Genesis 版本不一致")
    groups = {"all": stats(rows)}
    for split, ids in GROUPS.items():
        groups[split] = stats([r for r in rows if r["split"] == split])
        for o in ids:
            groups[o] = stats([r for r in rows if r["object"] == o])
    K.save(OUT / "metrics.json", groups)
    with (OUT / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["两组均用最新参数，按关闭/开启排列。仅限选定的高失稳样本。", "物体 摆放数 拿稳 成功率(%) 变化(百分点) 提起失稳 保持失稳 压坏 挽回 退步 新增损伤"]
    for name, g in groups.items():
        a, b = g["off"], g["on"]
        title = p["items"].get(name, {}).get("name", name)
        lines.append(
            f"{title} {g['n']} {a['held']}/{b['held']} {a['held_pct']:.2f}/{b['held_pct']:.2f} {g['delta_pp']:+.2f} "
            f"{a['lost_lift']}/{b['lost_lift']} {a['lost_hold']}/{b['lost_hold']} {a['broke']}/{b['broke']} "
            f"{g['saved']} {g['regressed']} {g['new_damage']}"
        )
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run(p):
    OUT.mkdir(parents=True, exist_ok=True)
    K.freeze(OUT / "protocol.json", p)
    for o, e in p["items"].items():
        if K.digest(D.mesh_path(D.OUT, o)) != e["mesh"]:
            raise ValueError(f"{o} 网格不符")
    shutil.copyfile(F.POLICY, OUT / "frozen.py")
    failed = []
    for split in GROUPS:
        for arm in ARMS:
            folder = OUT / split / arm
            folder.mkdir(parents=True, exist_ok=True)
            done = folder / "done.txt"
            if not done.exists():
                env = os.environ.copy()
                env.pop("FRONTEND_HOLDOUT", None)
                if split == "test":
                    env["FRONTEND_HOLDOUT"] = "1"
                print(split, arm, flush=True)
                with (folder / "run.log").open("a") as f:
                    ret = subprocess.run(
                        [sys.executable, "-u", "-m", "risk_mvp.frontend.contact_a", arm, split],
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                if ret.returncode:
                    failed.append(str(folder))
                    continue
            read_batch(split, arm, p)
            done.write_text("ok\n")
    if failed:
        raise SystemExit(f"未完成 {failed}，检查各批 run.log")
    report(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report", *ARMS])
    parser.add_argument("split", nargs="?", choices=list(GROUPS))
    args = parser.parse_args()
    A.P.require_5090()
    p = protocol()
    if args.command == "run":
        run(p)
    elif args.command == "report":
        if p != K.read(OUT / "protocol.json"):
            raise ValueError("协议变动")
        report(p)
    else:
        worker(args.split, args.command, p)
