"""复用已有 Astra 表面粗糙度等级，在固定 k 上校准有序乘数。"""
import math
from collections import Counter
from pathlib import Path

import torch

from risk_mvp.frontend import force_floor as A, hundred_b as B

OUT = Path("outputs/risk_mvp/floor_B")
GRADES = (1, 2, 3, 4, 5)


SOURCE = Path("tmp-friction-B-results/friction_B/roughness.json")


def load_grades():
    grades = A.K.read(SOURCE)
    split = B.groups()
    if set(grades) != set(split["train"] + split["test"]) or len(grades) != 99:
        raise ValueError("粗糙度清单与排除摄像头后的 99 件不符")
    for o, g in grades.items():
        if type(g) is not int or g not in GRADES:
            raise ValueError(f"{o} 粗糙度等级无效")
    return grades


def samples(rows, grades, k):
    valid = [r for r in rows if r["target_N"] is not None]
    counts = Counter(r["object"] for r in valid)
    return [
        (
            grades[r["object"]],
            math.log2(r["target_N"] * A.N.MU_NOM / (k[r["n"]] * r["mass"] * A.N.G)),
            1 / counts[r["object"]],
        )
        for r in valid
    ]


def solve(data):
    # 网格由大到小。每级的最优前缀只允许更光滑的等级取相同或更大的系数。
    levels = sorted({row[0] for row in data})
    g, y, w = torch.tensor(data, dtype=torch.float64, device="cuda:0").T
    grid = torch.arange(20, -21, -1, device=y.device, dtype=y.dtype) / 20
    err = y[:, None] - grid
    loss = torch.maximum(A.Q * err, (A.Q - 1) * err) * w[:, None]
    cost = torch.zeros_like(grid)
    back = []
    for level in levels:
        prefix, idx = cost.cummin(0)
        back.append(idx)
        cost = prefix + loss[g == level].sum(0) + grid.square()
    alpha = {}
    pos = cost.argmin()
    for level, idx in reversed(list(zip(levels, back))):
        alpha[level] = 2 ** grid[pos].item()
        pos = idx[pos]
    return alpha


def fit(rows, grades):
    ratios, fingers = A.reference(rows)
    k = {n: A.N.factor(ratios, fingers, A.Q, n) for n in (2, 3)}
    alpha = solve(samples(rows, grades, k))
    supported = {r["object"] for r in rows if r["target_N"] is not None}
    return dict(
        k=k,
        alpha=alpha,
        train_counts=dict(Counter(grades[o] for o in fingers)),
        labeled_counts=dict(Counter(grades[o] for o in supported)),
    )


def validate(rows, grades):
    folds = {}
    for o in sorted({r["object"] for r in rows}):
        model = fit([r for r in rows if r["object"] != o], grades)
        folds[o] = model
        for r in rows:
            if r["object"] != o:
                continue
            k = model["k"][r["n"]]
            alpha = model["alpha"].get(grades[o], 1.0)
            r.update(roughness=grades[o], k=k, alpha=alpha)
            for method, factor in (("fixed", 1.0), ("branch", alpha)):
                force = A.N.need_N(k * factor, r["mass"])
                r.update({method + "_" + key: v for key, v in A.evaluate(r, force).items()})
    return folds


def main():
    gpu = A.P.require_5090()
    grades = load_grades()
    rows, _ = A.inputs()
    if {r["object"] for r in rows} != set(A.D.split()["train"]):
        raise ValueError("校准范围异常")
    OUT.mkdir(parents=True, exist_ok=True)
    A.K.freeze(
        OUT / "inputs.json",
        dict(
            sha256=A.K.digest(SOURCE),
            roughness=grades,
        ),
    )
    folds = validate(rows, grades)
    A.report(rows, folds, gpu, OUT)
    model = fit(rows, grades)
    model["direction"] = "1 非常光滑，5 非常粗糙"
    model["mu_nom"] = A.N.MU_NOM
    model["quantile"] = A.Q
    model["objects"] = {
        o: dict(
            roughness=g,
            alpha=model["alpha"].get(g, 1.0),
            k={n: v * model["alpha"].get(g, 1.0) for n, v in model["k"].items()},
            calibrated=g in model["alpha"],
        )
        for o, g in grades.items()
    }
    model["by_grade"] = {}
    lines = ["branch 为粗糙度修正。以下系数来自全训练组，未用于留出评分。", "粗糙度 总件数 训练件数 有边界件数 边界数 系数 留出拿稳(固定/修正) 留出压坏(固定/修正)"]
    for g in GRADES:
        part = [r for r in rows if r["roughness"] == g]
        n = list(grades.values()).count(g)
        count = sum(r["target_N"] is not None for r in part)
        factor = model["alpha"].get(g)
        f, b = (A.metrics(part, key) for key in ("fixed", "branch"))
        model["by_grade"][g] = dict(objects=n, labels=count, alpha=factor, fixed=f, branch=b)
        value = f"{factor:.4f}" if factor is not None else "无样本，未校准"
        lines.append(
            f"{g} {n} {model['train_counts'].get(g,0)} {model['labeled_counts'].get(g,0)} {count} {value} "
            f"{f['held']}/{b['held']} {f['broke']}/{b['broke']}"
        )
    A.K.save(OUT / "calibration.json", model)
    with (OUT / "summary.txt").open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
