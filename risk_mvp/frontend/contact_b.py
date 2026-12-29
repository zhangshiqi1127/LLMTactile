"""contact-B：只跑固定手部 μ=1 的首抓，逐条对照 contact-A/off。"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from risk_mvp.frontend import contact_a as C, dataset100 as D, floor_c as F, censor_k as K

OUT = Path("outputs/risk_mvp/contact_B")
ARCHIVE = Path("tmp-contact-A-results/contact_A")
SPLITS = {o: s for s, ids in C.GROUPS.items() for o in ids}


def baseline(p):
    """只读旧组，不依赖 on 的状态，也无需重新导出旧轨迹。"""
    required = ["protocol.json"] + [
        f"{s}/off/{f}.json" for s in C.GROUPS for f in ("results", "picks", "contact")
    ]
    root = next((d for d in (C.OUT, ARCHIVE) if all((d / f).is_file() for f in required)), None)
    if root is None:
        raise FileNotFoundError("缺少 contact-A 的 test/off 或 train/off 完整结果。停止，不补跑。")
    old = K.read(root / "protocol.json")
    for key in ("groups", "items", "seeds", "policy", "k", "table", "split", "force", "stand"):
        if old[key] != p[key]:
            raise ValueError(f"与 contact-A 的 {key} 不一致")
    # 以下三个文件改为支持固定手端。其余控制和抓姿依赖必须相同。
    for name, digest in p["files"].items():
        if name not in ("contact_a.py", "floor_c.py", "dataset100.py") and old["files"][name] != digest:
            raise ValueError(f"控制依赖已变动 {name}")
    data = {}
    versions = set()
    for split, ids in C.GROUPS.items():
        folder = root / split / "off"
        meta = K.read(folder / "contact.json")
        versions.add(meta["engine"])
        if meta["objects"] != {o: dict(angular=False, mu=p["items"][o]["mu"]) for o in ids}:
            raise ValueError(f"{split} 并非原 off 组")
        rows = F.read_full(folder, ids, p["seeds"][split], p["k"])
        for o in ids:
            data[o] = [r for r in rows if r["object"] == o]
    if len(versions) != 1:
        raise ValueError("旧组 Genesis 版本不一致")
    return data, dict(engine=versions.pop(), sha256={f: K.digest(root / f) for f in required})


def protocol():
    p = C.protocol()
    old, source = baseline(p)
    if D.HAND_MU != 1.0:
        raise ValueError("方案 A 要求手端摩擦为 1.0")
    p.update(baseline=source, scheme="A", hand_mu=D.HAND_MU, angular=False, script=K.digest(__file__))
    p.pop("torsional_m")
    p.pop("rolling_m")
    return p, old


def check_scene(sc, mu):
    from ur7e_xhand_sim.build_assets import FINGERS

    solver = sc.scene.rigid_solver
    cfg = solver.rigid_config
    if cfg.enable_torsional_friction or cfg.enable_rolling_friction:
        raise ValueError("抗扭或滚动摩擦未关闭")
    values = solver.get_geoms_friction().cpu().numpy()
    ratios = solver.get_geoms_friction_ratio().cpu().numpy()

    def verify(geoms, target):
        idx = [g.idx for g in geoms]
        if not idx or not np.allclose(values[idx], target) or not np.allclose(ratios[:, idx], 1.0):
            raise ValueError(f"滑动摩擦回读异常，目标 {target}")

    for link in FINGERS.values():
        verify(sc.robot.get_link(link).geoms, 1.0)
    verify(sc.obj.geoms, mu)


def read_new(o, p):
    folder = OUT / o
    rows = F.read_full(folder, [o], p["seeds"][SPLITS[o]], p["k"])
    with np.load(folder / "signals.npz", allow_pickle=False) as signals:
        keys = sorted(zip(signals["object"], signals["layout"], signals["final"]))
    if keys != [(o, r["layout"], r["first"]) for r in rows]:
        raise ValueError(f"{o} 轨迹不完整")
    return rows


def paired(o, p, old):
    rows = C.compare(old[o], read_new(o, p), SPLITS[o])
    # contact-A 的通用配对函数使用 off/on，B 的输出改用明确的方案名。
    mu = p["items"][o]["mu"]
    for r in rows:
        r.update(old_contact_mu=mu, scheme_a_contact_mu=max(mu, D.HAND_MU))
    return rows


def worker(ids):
    import genesis as gs
    from risk_mvp import scene

    p, old = protocol()
    if str(gs.__version__) != p["baseline"]["engine"] or p != K.read(OUT / "protocol.json"):
        raise ValueError("版本或旧组数据发生变化")
    if K.digest(OUT / "frozen.py") != p["policy"]:
        raise ValueError("冻结策略变化")
    items = D.catalog()
    # 只读主进程准备的文件，防止多个进程同时重写 URDF。
    assets = Path("ur7e_xhand_sim/generated").resolve()
    robot = (assets / "ur7e_xhand.urdf", K.read(assets / "tactile_layout.json"))
    original = C.A.H.evaluate_object

    def evaluate(oid, policy, lays, runner, seed, log=print):
        check_scene(runner.sc, items[oid]["mu"])
        return original(oid, policy, lays, runner, seed, log)

    with patch.object(scene, "build", return_value=robot), patch.object(
        scene, "build_platform", return_value=(assets / "platform.urdf", None)
    ), patch.object(C.A.H, "evaluate_object", evaluate):
        for o in ids:
            split = SPLITS[o]
            if split == "test" and os.getenv("FRONTEND_HOLDOUT") != "1":
                raise SystemExit("请使用 run 入口")
            folder = OUT / o
            folder.mkdir(exist_ok=True)
            if not (folder / "results.json").exists():
                F.run_full(
                    {o: items[o]},
                    split,
                    p["seeds"][split],
                    p["k"],
                    OUT / "frozen.py",
                    folder,
                    angular=False,
                    trace=True,
                    match_hand_to_object=False,
                )
            if not (folder / "signals.npz").exists():
                D.phone15.cmd_signals(SimpleNamespace(run=folder))
            rows = paired(o, p, old)
            (folder / "done.txt").write_text("ok\n")
            print(o, C.stats(rows)["on"]["held"], "/24", flush=True)


def report(p, old):
    rows = [r for o in SPLITS for r in paired(o, p, old)]
    groups = {"all": rows, "changed": [r for r in rows if r["old_contact_mu"] != r["scheme_a_contact_mu"]]}
    for split, ids in C.GROUPS.items():
        groups[split] = [r for r in rows if r["split"] == split]
        for o in ids:
            groups[o] = [r for r in rows if r["object"] == o]
    metrics = {}
    lines = [
        "两组均关闭抗扭与滚动。旧组为 contact-A/off，新组手端 μ=1。仅限选定难例。",
        "物体 摆放数 接触μ(旧/新) 拿稳(旧/新) 成功率% 变化百分点 提起失稳 保持失稳 压坏 挽回 退步 新增损伤",
    ]
    for name, part in groups.items():
        m = C.stats(part)
        a, b = m.pop("off"), m.pop("on")
        metrics[name] = dict(**m, contact_a_off=a, scheme_a=b)
        title = p["items"].get(name, {}).get("name", "接触μ变化" if name == "changed" else name)
        mu = (
            f"{part[0]['old_contact_mu']:.3f}/{part[0]['scheme_a_contact_mu']:.3f}"
            if name in SPLITS
            else "-"
        )
        lines.append(
            f"{title} {m['n']} {mu} {a['held']}/{b['held']} {a['held_pct']:.2f}/{b['held_pct']:.2f} {m['delta_pp']:+.2f} "
            f"{a['lost_lift']}/{b['lost_lift']} {a['lost_hold']}/{b['lost_hold']} {a['broke']}/{b['broke']} "
            f"{m['saved']} {m['regressed']} {m['new_damage']}"
        )
    K.save(OUT / "metrics.json", metrics)
    with (OUT / "pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheme_a" + k[2:] if k == "on" or k.startswith("on_") else k for k in rows[0]])
        w.writerows(r.values() for r in rows)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run(p, old, jobs):
    from risk_mvp import scene

    OUT.mkdir(parents=True, exist_ok=True)
    K.freeze(OUT / "protocol.json", p)
    pending = []
    for o in SPLITS:
        if (OUT / o / "done.txt").exists():
            paired(o, p, old)
            continue
        if K.digest(D.mesh_path(D.OUT, o)) != p["items"][o]["mesh"]:
            raise ValueError(f"{o} 网格变化")
        pending.append(o)
    if pending:
        shutil.copyfile(F.POLICY, OUT / "frozen.py")
        scene.build()
        scene.build_platform()
        workers = []
        for i in range(min(jobs, len(pending))):
            ids = pending[i::jobs]
            env = dict(os.environ, FRONTEND_HOLDOUT="1" if any(SPLITS[o] == "test" for o in ids) else "0")
            with (OUT / f"worker_{i}.log").open("a") as log:
                print("并行批次", i, ids, flush=True)
                workers.append(
                    subprocess.Popen(
                        [sys.executable, "-u", "-m", "risk_mvp.frontend.contact_b", "worker", *ids],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        failed = [i for i, proc in enumerate(workers) if proc.wait()]
        if failed:
            raise SystemExit(f"未完成批次 {failed}，检查 worker 日志。已保存的抓取不重跑。")
    report(p, old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report", "worker"])
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    C.A.P.require_5090()
    if args.command == "worker":
        worker(args.ids)
    else:
        p, old = protocol()
        if args.command == "run":
            run(p, old, args.jobs)
        else:
            if K.read(OUT / "protocol.json") != p:
                raise ValueError("协议变动")
            report(p, old)
