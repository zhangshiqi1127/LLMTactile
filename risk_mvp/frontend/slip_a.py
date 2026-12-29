"""slip-A：用提起开始后的前五帧触觉预测后续失稳，逐物体留出。"""
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from risk_mvp.frontend import friction_c as C

OUT = Path("outputs/risk_mvp/slip_A")
N = 5
FIELDS = [
    "mean_fn",
    "min_fn",
    "mean_ft",
    "max_ft",
    "max_ratio",
    "mean_ratio",
    "weakest_share",
    "fn_change",
    "ft_change",
    "ratio_change",
    "fn_variation",
    "ratio_variation",
]
MODES = ("fb", "fb_slip", "fb_finger")


def features(fn, ft):
    if fn.shape != ft.shape or len(fn) != N or not np.isfinite([fn, ft]).all():
        raise ValueError("触觉窗口错误")
    # 小法向力时限制分母，避免放大噪声。
    ratio = ft / np.maximum(fn, 0.2)
    normal = fn.mean(0)

    def change(a):
        return a[-2:].mean() - a[:2].mean()

    return [
        normal.mean(),
        normal.min(),
        ft.mean(),
        ft.mean(0).max(),
        ratio.mean(0).max(),
        ratio.mean(),
        normal.min() / max(normal.sum(), 0.2),
        change(fn),
        change(ft),
        change(ratio),
        fn.std(0).mean(),
        ratio.std(0).mean(),
    ]


def window(phase, has, fn, ft):
    lift = np.flatnonzero(phase == 1)[:N]
    if len(lift) != N or not has[lift].all():
        return None
    return features(fn[lift], ft[lift])


def inputs(*, rolling=None):
    rows, x = [], []
    audit = {}
    for mode in MODES:
        for split in ("train", "test"):
            run = f"{mode}_{split}"
            raw = json.loads(C.archive(run, "results.json"))["records"]
            lookup = {(r["object"], r["layout"]): r for r in raw}
            with np.load(io.BytesIO(C.archive(run, "signals.npz")), allow_pickle=False) as data:
                a = dict(data)
            keys = list(zip(a["object"], a["layout"]))
            if len(keys) != len(raw) or set(keys) != set(lookup):
                raise ValueError(run)
            for i, key in enumerate(keys):
                oid, layout = key
                count = audit.setdefault(str(oid), Counter())
                r = lookup[key]
                if r["n_attempts"] != 1:
                    count["retry"] += 1
                    continue
                outcome = r["first"]
                if outcome != a["final"][i]:
                    raise ValueError(key)
                if outcome not in ("held", "lost_lift", "lost_hold"):
                    count["excluded_" + outcome] += 1
                    continue
                fingers = len(a["fingers"][i].split(","))
                phase = a["phase"][i]
                has = a["has"][i, :, :fingers]
                values = window(phase, has, a["fn"][i, :, :fingers], a["ft"][i, :, :fingers])
                if values is None:
                    count["no_window"] += 1
                    continue
                count[outcome] += 1
                # 仅用于事后计算预警提前量，不作为模型输入。
                loss = np.flatnonzero((phase > 0) & ~has.all(1))
                lead = int(loss[0] - np.flatnonzero(phase == 1)[N - 1]) if len(loss) else None
                rows.append(
                    dict(
                        object=str(oid),
                        layout=int(layout),
                        mode=mode,
                        outcome=outcome,
                        lost=int(outcome != "held"),
                        lead_ticks=lead,
                    )
                )
                if rolling is not None:
                    values = rolling(phase, has, a["fn"][i, :, :fingers], a["ft"][i, :, :fingers])
                x.append(values)
    if len(audit) != 15 or len(rows) != 565 or sum(r["lost"] for r in rows) != 117:
        raise ValueError("历史样本数量异常")
    return rows, (np.asarray(x) if rolling is None else x), audit


def folds(rows):
    ids = np.array([r["object"] for r in rows])
    for o in sorted(set(ids)):
        yield np.flatnonzero(ids != o), np.flatnonzero(ids == o)


def classify(train, y, test):
    # 每折仅用训练物体标准化，正负两类总权重相同。固定 L2，截距不惩罚。
    center = train.mean(0)
    scale = train.std(0, unbiased=False).clamp_min(1e-6)

    def design(a):
        return torch.cat([torch.ones_like(a[:, :1]), (a - center) / scale], dim=1)

    z = design(train)
    weights = len(y) / 2 / torch.where(y > 0, y.sum(), len(y) - y.sum())
    reg = torch.eye(z.shape[1], device=z.device, dtype=z.dtype) * 4
    reg[0, 0] = 0
    coef = torch.zeros_like(z[0])
    for _ in range(20):
        p = (z @ coef).sigmoid()
        grad = z.T @ (weights * (p - y)) + reg @ coef
        h = z.T @ ((weights * p * (1 - p))[:, None] * z) + reg
        coef -= torch.linalg.solve(h, grad)
    return (design(test) @ coef).sigmoid()


def metrics(rows):
    pos = [r for r in rows if r["lost"]]
    neg = [r for r in rows if not r["lost"]]
    hit = [r for r in pos if r["alert"]]
    false = sum(r["alert"] for r in neg)
    auc = None
    if pos and neg:
        diff = np.subtract.outer([r["score"] for r in pos], [r["score"] for r in neg])
        auc = float((diff > 0).mean() + 0.5 * (diff == 0).mean())
    leads = [r["lead_ticks"] for r in hit if r["lead_ticks"] is not None]
    return dict(
        n=len(rows),
        lost=len(pos),
        held=len(neg),
        hit=len(hit),
        false_alerts=false,
        recall=len(hit) / len(pos) if pos else None,
        false_rate=false / len(neg) if neg else None,
        precision=len(hit) / (len(hit) + false) if hit or false else None,
        auc=auc,
        median_lead_ticks=float(np.median(leads)) if leads else None,
    )


def report(rows, audit, out):
    groups = {"all": metrics(rows)}
    for field in ("mode", "object"):
        for name in sorted({r[field] for r in rows}):
            groups[name] = metrics([r for r in rows if r[field] == name])
    lines = ["提起开始后的前五帧触觉预测后续失稳，三种控制方式共享布局。", "分组 样本数 命中/失稳 误报/拿稳 AUC 命中时提前帧数中位数"]
    for key, m in groups.items():
        auc = "-" if m["auc"] is None else f"{m['auc']:.3f}"
        lines.append(
            f"{key} {m['n']} {m['hit']}/{m['lost']} {m['false_alerts']}/{m['held']} {auc} {m['median_lead_ticks']}"
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "metrics.json").write_text(
        json.dumps(dict(archive=C.REV, features=FIELDS, groups=groups, audit=audit), indent=2) + "\n"
    )
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    print(C.require_5090())
    rows, x, audit = inputs()
    data = torch.tensor(x, device="cuda:0", dtype=torch.float64)
    y = data.new_tensor([r["lost"] for r in rows])
    for train, test in folds(rows):
        scores = classify(data[train], y[train], data[test]).tolist()
        if not np.isfinite(scores).all():
            raise ValueError("分数无效")
        for i, s in zip(test, scores):
            rows[i].update(score=s, alert=int(s >= 0.5))
    report(rows, audit, OUT)


if __name__ == "__main__":
    main()
