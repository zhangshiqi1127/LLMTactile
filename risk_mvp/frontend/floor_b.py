"""复用已有 Astra 易滑等级，在固定 k 上校准有序乘数。"""
import argparse
import math
from collections import Counter
from pathlib import Path

import torch

from risk_mvp.frontend import force_floor as A, hundred_b as B

OUT = Path("outputs/risk_mvp/floor_B")
GRADES = (1, 2, 3, 4, 5)


def normalize(raw, items, direction, field=None):
    # 内部统一为 1 最易滑，5 最防滑。只按唯一物体编号关联。
    if direction not in ("higher-slip", "higher-grip"):
        raise ValueError("需确认等级方向")
    ids = {o: v["dataset_id"] for o, v in items.items()}
    if set(raw) == set(ids):
        ids = {o: o for o in ids}
    elif set(raw) != set(ids.values()):
        raise ValueError("评级必须覆盖原始 100 件，使用仿真 ID 或数据集 ID")
    result = {}
    for o, key in ids.items():
        g = raw[key] if field is None else raw[key][field]
        if type(g) is not int or g not in GRADES:
            raise ValueError(f"{key} 的易滑等级无效")
        result[o] = 6 - g if direction == "higher-slip" else g
    return result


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
    # 对数档位上的 60% 分位损失，正则项使小样本等级倾向不修正。
    g, y, w = torch.tensor(data, dtype=torch.float64, device="cuda:0").T
    grid = torch.arange(21, device=y.device, dtype=y.dtype) / 20
    alpha = {3: 1.0}
    for sign, outer, inner in ((1, 1, 2), (-1, 5, 4)):
        err = y[:, None] - sign * grid
        loss = torch.maximum(A.Q * err, (A.Q - 1) * err) * w[:, None]

        def cost(level):
            return loss[g == level].sum(0) + grid.square()

        # 外侧等级的修正幅度至少等于内侧，平局优先更接近原式的解。
        scores = cost(outer)[:, None] + cost(inner)[None, :]
        scores.masked_fill_(grid[:, None] < grid[None, :], float("inf"))
        i, j = divmod(int(scores.argmin().item()), len(grid))
        alpha[outer] = 2 ** (sign * i / 20)
        alpha[inner] = 2 ** (sign * j / 20)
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
            alpha = model["alpha"][grades[o]]
            r.update(grade=grades[o], k=k, alpha=alpha)
            for method, factor in (("fixed", 1.0), ("branch", alpha)):
                force = A.N.need_N(k * factor, r["mass"])
                r.update({method + "_" + key: v for key, v in A.evaluate(r, force).items()})
    return folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grades", type=Path, required=True)
    parser.add_argument("--direction", choices=["higher-slip", "higher-grip"], required=True)
    parser.add_argument("--field")
    args = parser.parse_args()
    gpu = A.P.require_5090()
    grades = normalize(A.K.read(args.grades), A.D.catalog(), args.direction, args.field)
    rows, _ = A.inputs()
    if {r["object"] for r in rows} != set(A.D.split()["train"]):
        raise ValueError("校准范围异常")
    OUT.mkdir(parents=True, exist_ok=True)
    A.K.freeze(
        OUT / "inputs.json",
        dict(
            sha256=A.K.digest(args.grades),
            direction=args.direction,
            field=args.field,
            normalized_1_most_slippery=grades,
        ),
    )
    folds = validate(rows, grades)
    A.report(rows, folds, gpu, OUT)
    model = fit(rows, grades)
    model["direction"] = "1 最易滑，5 最防滑"
    model["mu_nom"] = A.N.MU_NOM
    model["quantile"] = A.Q
    model["objects"] = {
        o: dict(
            grade=g,
            alpha=model["alpha"][g],
            k={n: v * model["alpha"][g] for n, v in model["k"].items()},
            excluded=o == B.EXCLUDED,
        )
        for o, g in grades.items()
    }
    A.K.save(OUT / "calibration.json", model)
    lines = ["branch 为分级修正。以下为全部训练物体校准值，未用于留出评分。", "等级(1最易滑) 训练件数 有边界件数 修正系数"]
    for g in GRADES:
        lines.append(
            f"{g} {model['train_counts'].get(g,0)} {model['labeled_counts'].get(g,0)} {model['alpha'][g]:.4f}"
        )
    with (OUT / "summary.txt").open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
