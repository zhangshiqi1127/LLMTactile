"""censor-V：冻结 T 的抓姿和损伤上限，用所选抓姿的受力平衡解调整防滑下限。"""
import argparse
from collections import defaultdict
import csv
from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from risk_mvp import objects
from risk_mvp.frontend import (
    censor_k as K,
    censor_l as L,
    censor_p as P,
    censor_r as R,
    censor_t as T,
    dataset52 as D,
    eval_stages,
    grasp_need,
    harness as H,
    need_force as N,
    slip_reflex as FB,
)

SOURCE = Path("tmp-censor-T-results/censor_T")
OUT = Path("outputs/risk_mvp/censor_V")


def threshold(levels):
    """仅使用首次拿住前一档在提起或保持时失去接触的摆放。"""
    prev = None
    for level, label in sorted(levels.items()):
        if label == "held":
            return level if prev in L.LATE else None
        prev = label
    return None


def predict(obs, plan):
    # plan_need 是最大指尖法向力与重量的比值，不含 O02 的排序惩罚。
    value = grasp_need.plan_need(obs, plan)
    return float(value) if np.isfinite(value) and value > 0 else None


def scales(examples, quantile):
    """两指、三指分别校准，各物体在相应组内等权。"""
    result = {}
    for n in (2, 3):
        ratios = defaultdict(list)
        for x in examples:
            if x["fingers"] == n and x["unit"] is not None:
                ratios[x["object"]].append(x["held_N"] / (x["unit"] * x["mass_kg"] * N.G))
        count = sum(map(len, ratios.values()))
        factor = N.quantile(ratios, quantile, ratios) if len(ratios) >= N.MIN_OBJECTS else None
        result[str(n)] = dict(factor=factor, objects=len(ratios), layouts=count)
    return result


def requirement(baseline, unit, mass, factor):
    if unit is None or factor is None:
        return baseline
    # 仅允许在基线附近上下一个采集档位，最后仍受 T 的逐指上限约束。
    return max(N.NEED_MIN_N, float(np.clip(unit * mass * N.G * factor, baseline / 2, baseline * 2)))


def examples():
    from risk_mvp.scene import OBJECT_XY, TABLE_TOP_Z

    props = K.read(T.PRIOR)
    levels = {}
    for label, level in K.LEVELS.items():
        rows = K.records(L.SOURCE / "data" / label, label, "d52_train")
        levels[level] = {(r["object"], r["layout"]): r for r in rows}
    selected = []
    for oid in D.split()["d52_train"]:
        print("复核抓姿", oid, flush=True)
        info = objects.load(oid)
        height = TABLE_TOP_Z + (info.get("stand") or {}).get("lift", 0.0) + info["extent_m"][2] / 2 + 0.001
        center = np.array([*OBJECT_XY, height])
        lays = H.layouts(oid, K.LAYOUTS, K.COLLECT_SEED)
        runner = SimpleNamespace(
            hull=np.asarray(info["mesh"].convex_hull.vertices, float),
            centers=np.array([center + [*x["shift_xy"], 0.0] for x in lays]),
        )
        observations = H.first_observations(oid, lays, runner, K.COLLECT_SEED)
        for layout, obs in enumerate(observations):
            batch = {level: rows[oid, layout] for level, rows in levels.items()}
            target = threshold({level: r["first"] for level, r in batch.items()})
            if target is None:
                continue
            p = K.agent_O02.plan(obs)
            validated, err = H.api.validate(p)
            if err or any(H.plan_json(validated) != r["attempts"][0]["plan"] for r in batch.values()):
                raise ValueError(f"{oid} / {layout} 无法复现八档抓姿：{err}")
            selected.append(
                dict(
                    object=oid,
                    layout=layout,
                    fingers=len(validated["press"]),
                    mass_kg=props[oid]["mass_kg"],
                    unit=predict(obs, p),
                    held_N=target,
                )
            )
    return selected


def assets(root):
    original = objects.mesh_path
    berry = original(K.BERRY, root / "assets")

    def mesh(oid, root=objects.ASSETS):
        return berry if oid == K.BERRY else original(oid, root)

    return patch.object(objects, "mesh_path", mesh)


def prepare(root):
    T.prepare(root)  # 检查 5090、原版网格和冻结参数
    if K.read(SOURCE / "run.json") != K.read(root / "run.json"):
        raise ValueError("与 T 的设备或冻结参数不一致")
    stamp = dict(script=K.digest(__file__), baseline=K.digest(T.__file__))
    for split in L.JOBS:
        T.paired(SOURCE, split)
        stamp[split] = K.digest(SOURCE / "eval" / f"{L.BASE}_{split}" / "results.json")
    for label in K.LEVELS:
        stamp[label] = K.digest(L.SOURCE / "data" / label / "results.json")
    K.freeze(root / "calibration_inputs.json", stamp)
    if not (root / "scale.json").exists():
        D.install(root / "manifest.json")
        with assets(root):
            data = examples()
        if len(data) != 397:
            raise ValueError("训练摆放数量与 K 的 397 个有效转折不符")
        result = scales(data, K.read(root / "need.json")["quantile"])
        K.save(root / "calibration.json", data)
        if not any(x["factor"] is not None for x in result.values()):
            raise ValueError("可用的抓姿力学解不足，停止，不重复 T")
        K.save(root / "scale.json", result)
        print("校准", len(data), result, flush=True)
    K.freeze(root / "scale_hash.json", dict(scale=K.digest(root / "scale.json")))


def pose_loop(need, factors):
    class PoseLoop(N.need_loop(need)):
        def __init__(self, *args, units, **kwargs):
            super().__init__(*args, **kwargs)
            if len(units) != self.E or self.q != "moduleB_fb_q":
                raise ValueError("摆放数或控制方式不符")
            self.units = units
            self.factor = factors[str(len(self.fingers))]["factor"]
            self.needs = np.array([requirement(self.need, u, self.mass_hat, self.factor) for u in units])
            self.floors = np.minimum(self.needs, self.q_hi)
            # 每行对应一个摆放。沿用 T 的手指比例和合拢、预加载、分力流程。
            self.base_floor = self.floors[:, None] * (self.base_floor / self.q_lo)
            self.start[:] = self.base_floor
            for i, f in enumerate(self.fingers):
                self.targets[f][:] = self.start[:, i]

        def summary(self, e):
            r = super().summary(e)
            r.update(
                base_need_N=r["need_N"],
                need_N=round(float(self.needs[e]), 3),
                q_lo_N=round(float(self.floors[e]), 3),
                over_cap=bool(self.needs[e] > self.q_hi),
                unit_need=self.units[e],
                pose_fallback=self.units[e] is None or self.factor is None,
            )
            return r

    return PoseLoop


def worker(root, split):
    P.require_5090()
    if K.digest(root / "scale.json") != K.read(root / "scale_hash.json")["scale"]:
        raise ValueError("校准系数已变动")
    D.install(root / "manifest.json")
    L.verify_layouts(split)
    K.censor_c.install_sustained()
    loop = pose_loop(K.read(root / "need.json"), K.read(root / "scale.json"))
    original = H.evaluate_object

    def evaluate(oid, policy, lays, runner, seed, log=print):
        # evaluate_object 首抓按环境索引遍历。不同手型分批执行，但每批仍有完整的 E 个槽位。
        units = []

        def plan(obs):
            p = policy.plan(obs)
            units.append(predict(obs, p))
            return p

        with patch.object(FB, "FBLoop", partial(loop, units=units)):
            return original(oid, SimpleNamespace(plan=plan), lays, runner, seed, log)

    def check_assets(ids):
        for oid in ids:
            if not objects.mesh_path(oid).is_file():
                raise FileNotFoundError(objects.mesh_path(oid))

    out = root / "eval" / f"{L.BASE}_{split}"
    argv = [
        "eval_stages.py",
        "run",
        "--policy",
        K.agent_O02.__file__,
        "--split",
        split,
        "--seed",
        str(K.SEEDS[split]),
        "--layouts",
        str(K.LAYOUTS),
        "--damage",
        "--hold",
        "moduleB_fb_q",
        "--astra",
        str(root / "props/translator.json"),
        "--out",
        str(out),
    ]
    with (
        assets(root),
        patch.object(objects, "download", check_assets),
        patch.object(H, "evaluate_object", evaluate),
        patch.object(H, "MAX_ATTEMPTS", 1),
        patch.object(FB, "belief_quantile", R.with_margin),
        patch.object(sys, "argv", argv),
    ):
        eval_stages.main()
    paired(root, split)


def paired(root, split):
    ref = T.paired(SOURCE, split)[1]
    out = root / "eval" / f"{L.BASE}_{split}"
    rows = K.records(out, L.BASE, split)
    props = K.read(T.PRIOR)
    if K.read(out / "results.json")["astra_props"] != {o: props[o] for o in D.split()[split]}:
        raise ValueError("未使用 S 的预测")
    scales_by_hand = K.read(root / "scale.json")
    need = K.read(SOURCE / "need.json")
    for a, b in zip(ref, rows, strict=True):
        x, y = a["attempts"][0], b["attempts"][0]
        t, v = x["force_module"], y["force_module"]
        n = str(len(y["plan"]["press"]))
        mass = props[b["object"]]["mass_kg"]
        fallback = N.need_N(need["k"][n], mass)
        f = scales_by_hand[n]["factor"]
        expected = requirement(fallback, v["unit_need"], mass, f)
        if (
            any(a[k] != b[k] for k in ("object", "layout", "yaw_deg", "mu", "mass_factor"))
            or x["plan"] != y["plan"]
            or abs(x["threshold_N"] - y["threshold_N"]) > 1e-9
            or t["q_hi_N"] != v["q_hi_N"]
            or t["need_N"] != v["base_need_N"]
            or v["slip_tightens"]
            or v["need_N"] != round(expected, 3)
            or abs(v["q_lo_N"] - min(expected, t["q_hi_N"])) > 0.0011
            or v["pose_fallback"] != (v["unit_need"] is None or f is None)
        ):
            raise ValueError(f"{b['object']} / {b['layout']} 配对或力控参数错误")
    return ref, rows


def report(root):
    runs = {"K": [], "T": [], "V": []}
    for split in L.JOBS:
        old, new = paired(root, split)
        runs["K"].extend(L.baseline(split))
        runs["T"].extend(old)
        runs["V"].extend(new)
    subsets = {key: set() for key in ("fallback", "lowered", "raised", "same_floor")}
    with (root / "forces.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "object",
                "layout",
                "fingers",
                "unit_need",
                "fallback",
                "T_need",
                "V_need",
                "T_floor",
                "V_floor",
                "cap",
                "T_outcome",
                "V_outcome",
            ]
        )
        for i, (a, b) in enumerate(zip(runs["T"], runs["V"], strict=True)):
            t = a["attempts"][0]["force_module"]
            att = b["attempts"][0]
            v = att["force_module"]
            diff = v["q_lo_N"] - t["q_lo_N"]
            group = "same_floor" if not diff else "raised" if diff > 0 else "lowered"
            subsets[group].add(i)
            if v["pose_fallback"]:
                subsets["fallback"].add(i)
            w.writerow(
                [
                    b["object"],
                    b["layout"],
                    len(att["plan"]["press"]),
                    v["unit_need"],
                    v["pose_fallback"],
                    t["need_N"],
                    v["need_N"],
                    t["q_lo_N"],
                    v["q_lo_N"],
                    v["q_hi_N"],
                    a["first"],
                    b["first"],
                ]
            )
    L.write_report(root, runs, subsets)
    names = {o: e["name"] for o, e in D.all_objects().items()}
    groups = {**D.split(), "all": tuple(names), "test_other17": set(D.split()["d52_test"]) - T.FOCUS}
    groups.update({o: (o,) for o in names})
    lines = ["以下对比 T 和 V，按首次成功、压坏和掉落统计次数与百分点变化。"]
    table = []
    for group, ids in groups.items():
        idx = {i for i, r in enumerate(runs["T"]) if r["object"] in ids}
        t, v = [[runs[m][i] for i in sorted(idx)] for m in ("T", "V")]
        a, b = K.stats(t), K.stats(v)
        row = dict(group=group, name=names.get(group, ""), n=len(t), **L.transitions(t, v))
        row.update({k: len(idx & members) for k, members in subsets.items()})
        line = [group]
        for key, label in [("held", "无损拿住"), ("broke", "压坏"), ("dropped", "掉落"), ("missed", "未抓到")]:
            delta = 100 * (b[key] - a[key]) / len(t)
            row.update({"T_" + key: a[key], "V_" + key: b[key], key + "_pp": round(delta, 3)})
            line.append(f"{label} {a[key]}→{b[key]} ({delta:+.2f})")
        table.append(row)
        if group not in names:
            lines.append("  ".join(line))
    with (root / "T_vs_V.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    with (root / "summary.txt").open("a") as f:
        print(*lines, sep="\n", file=f)
    print(*lines, sep="\n")


def run(root):
    prepare(root)
    L.run_batches(root, "risk_mvp.frontend.censor_v", prefix=L.BASE)
    report(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "report", "worker"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--out", type=Path, default=OUT)
        if command == "worker":
            cmd.add_argument("split", choices=L.JOBS)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.out, args.split)
    elif args.command == "report":
        report(args.out)
    else:
        run(args.out)
