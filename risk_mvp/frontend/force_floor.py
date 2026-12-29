"""ForceBelief 离线防滑分支。输出拇指目标力，不改损伤分支和控制器。"""
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from risk_mvp.frontend import censor_k as K, censor_p as P, dataset100 as D
from risk_mvp.frontend import friction_a as V, need_force as N

ROOT = V.SOURCE
OUT = Path("outputs/risk_mvp/floor_A")
LEVELS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
MODES = ("pinch", "tripod", "wrap")
COLUMNS = [*V.COLUMNS, *MODES, "grasp_height", "side_offset", "approach_vertical"]
ALPHA = 10.0
Q = 0.6


def target(outcomes):
    # 只监督首次拿稳档，前一档必须在提起或保持时掉落。
    if "held" not in outcomes:
        return None, "never_held"
    i = outcomes.index("held")
    if i == 0:
        return None, "lowest_held"
    if "broke" in outcomes[:i] or outcomes[i - 1] not in ("lost_lift", "lost_hold"):
        return None, "ambiguous"
    return LEVELS[i], "bracket"


def features(attrs, grade, geom, plan):
    if plan["finger_set"] not in MODES:
        raise ValueError(plan["finger_set"])
    x, y, z = plan["offset"]
    a = np.array(plan["approach"])
    return (
        V.features(attrs, grade, geom)
        + [float(plan["finger_set"] == m) for m in MODES]
        + [z, math.hypot(x, y), float(a[2] / max(np.linalg.norm(a), 1e-8))]
    )


def inputs():
    ids = sorted(D.split()["train"])
    if ids != sorted(K.read(ROOT / "train_ids.json")) or len(ids) != 70:
        raise ValueError("百件划分不一致")
    attrs, grades, geom = [K.read(ROOT / f"{name}.json") for name in ("attributes", "grades5", "features")]
    pairs = {(o, i): {} for o in ids for i in range(24)}
    signatures = {}
    for path in sorted((ROOT / "data").glob("*/results.json")):
        level = float(K.read(path.parent / "level.json")["level"])
        records = K.read(path)["records"]
        if len(records) != len(pairs):
            raise ValueError(path)
        for r in records:
            key = (r["object"], r["layout"])
            a = r["attempts"][0]
            if r["n_attempts"] != 1 or a["forces_used"]["thumb"] != level or level in pairs[key]:
                raise ValueError(key)
            # 真值仅用来核验同一次摆放，不进入特征。
            sig = (r["yaw_deg"], r["mass_factor"], r["mu"], a["threshold_N"], a["plan"])
            if signatures.setdefault(key, sig) != sig:
                raise ValueError(f"八档未配对 {key}")
            pairs[key][level] = r["first"]
    rows, x = [], []
    for (o, i), lv in pairs.items():
        if sorted(lv) != list(LEVELS):
            raise ValueError((o, i))
        plan = signatures[o, i][-1]
        outcomes = [lv[k] for k in LEVELS]
        force, reason = target(outcomes)
        rows.append(
            dict(
                object=o,
                layout=i,
                hand=plan["finger_set"],
                n=len(plan["press"]),
                mass=geom[o]["mass_kg"],
                target_N=force,
                reason=reason,
                outcomes=outcomes,
            )
        )
        x.append(features(attrs[o], grades[o], geom[o], plan))
    return rows, np.array(x, dtype=float)


def train_branch(x, rows):
    """以物体等权学习 log2(首次拿稳档 / 重力)，残差分位数用于施力余量。"""
    P.require_5090()
    ids = [i for i, r in enumerate(rows) if r["target_N"] is not None]
    counts = Counter(rows[i]["object"] for i in ids)

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float64, device="cuda:0")

    a = tensor(x[ids])
    y = tensor([math.log2(rows[i]["target_N"] / (rows[i]["mass"] * N.G)) for i in ids])
    w = tensor([1 / counts[rows[i]["object"]] for i in ids])
    center = (a * w[:, None]).sum(0) / w.sum()
    scale = (((a - center) ** 2 * w[:, None]).sum(0) / w.sum()).sqrt()
    keep = scale > 1e-6
    z = (a[:, keep] - center[keep]) / scale[keep]
    intercept = (w @ y) / w.sum()
    reg = torch.eye(z.shape[1], device=z.device, dtype=z.dtype) * ALPHA
    beta = torch.zeros_like(center)
    beta[keep] = torch.linalg.solve(z.T @ (z * w[:, None]) + reg, z.T @ (w * (y - intercept))) / scale[keep]
    bias = intercept - center @ beta
    error = y - (a @ beta + bias)
    order = error.argsort()
    margin = error[order][torch.searchsorted(w[order].cumsum(0), Q * w.sum())]
    return dict(
        columns=COLUMNS,
        weights=beta.tolist(),
        bias=bias.item(),
        margin=margin.item(),
        sigma_log2=((w @ error.square()) / w.sum()).sqrt().item(),
        objects=len(counts),
        labels=len(ids),
        quantile=Q,
        alpha=ALPHA,
    )


def predict_floor(model, values, mass):
    log_ratio = np.dot(values, model["weights"]) + model["bias"] + model["margin"]
    if not math.isfinite(log_ratio):
        raise ValueError("防滑力预测无效")
    return max(N.NEED_MIN_N, float(mass * N.G * 2**log_ratio))


def reference(rows):
    # 与原固定 k 校准保持同一口径，按每件物体最常用的手指数分组。
    ratios, fingers = {}, {}
    for o in sorted({r["object"] for r in rows}):
        part = [r for r in rows if r["object"] == o]
        ns = [r["n"] for r in part]
        fingers[o] = max(sorted(set(ns)), key=ns.count)
        ratios[o] = []
        for r in part:
            if r["n"] != fingers[o]:
                continue
            levels = {f: v if v in ("held", "broke") else "dropped" for f, v in zip(LEVELS, r["outcomes"])}
            t = N.needed(levels)
            if t is not None:
                ratios[o].append(t / (r["mass"] * N.G / N.MU_NOM))
    return ratios, fingers


def evaluate(r, force):
    # 32 N 超出 25 N 电机上限，仅用于辨识边界，不作为可执行档。
    index = min(range(len(LEVELS) - 1), key=lambda i: abs(math.log2(force / LEVELS[i])))
    result = dict(need_N=force, level_N=LEVELS[index], outcome=r["outcomes"][index])
    if r["target_N"] is not None:
        result["error_steps"] = abs(math.log2(force / r["target_N"]))
    return result


def metrics(rows, key):
    counts = Counter(r[key + "_outcome"] for r in rows)
    objects = {}
    for r in rows:
        if r["target_N"] is not None:
            objects.setdefault(r["object"], []).append(r[key + "_error_steps"])
    return dict(
        n=len(rows),
        held=counts["held"],
        broke=counts["broke"],
        lost=counts["lost_lift"] + counts["lost_hold"],
        outcomes=dict(counts),
        mae_steps=float(np.mean([np.mean(v) for v in objects.values()])) if objects else None,
    )


def main():
    gpu = P.require_5090()
    rows, x = inputs()
    ratios, fingers = reference(rows)
    models = {}
    for o in sorted(fingers):
        tr = [i for i, r in enumerate(rows) if r["object"] != o]
        model = train_branch(x[tr], [rows[i] for i in tr])
        models[o] = model
        for i, r in enumerate(rows):
            if r["object"] != o:
                continue
            k = N.factor(ratios, fingers, Q, r["n"], leave=o)
            for key, force in (
                ("fixed", N.need_N(k, r["mass"])),
                ("branch", predict_floor(model, x[i], r["mass"])),
            ):
                r.update({key + "_" + name: value for name, value in evaluate(r, force).items()})
    report(rows, models, gpu, OUT)


def report(rows, models, gpu, out):
    out.mkdir(parents=True, exist_ok=True)

    def compare(part):
        return {k: metrics(part, k) for k in ("fixed", "branch")}

    summary = dict(
        gpu=gpu,
        labels=dict(Counter(r["reason"] for r in rows)),
        overall=compare(rows),
        objects={o: compare([r for r in rows if r["object"] == o]) for o in models},
    )
    K.save(out / "metrics.json", summary)
    K.save(out / "folds.json", models)
    fields = list(dict.fromkeys(k for r in rows for k in r if k != "outcomes"))
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["八档离线查表，未接损伤上限，不代表端到端成功率。", "方法 摆放数 拿稳 压坏 提起或保持掉落 可辨识样本平均档位误差"]
    for key, m in summary["overall"].items():
        lines.append(f"{key} {m['n']} {m['held']} {m['broke']} {m['lost']} {m['mae_steps']:.3f}")
    print("\n".join(lines))
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
