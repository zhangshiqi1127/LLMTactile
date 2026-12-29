"""用已有视觉语义预测滑动接触系数。只做离线验证，不写回物体参数。"""
import csv
import math
from pathlib import Path
from statistics import mean, median

import torch

from risk_mvp.frontend import censor_k as K, censor_p as P, censor_s as S, dataset100 as D, hundred_b as B

SOURCE = Path("tmp-hundred-results/hundred_review")
OUT = Path("outputs/risk_mvp/friction_A")
COLUMNS = [
    *S.MATERIALS,
    *S.FLAGS,
    "grade",
    "confidence",
    "log_mass_kg",
    "log_short_m",
    "log_mid_m",
    "log_long_m",
]
ALPHA = 4.0


def features(attrs, grade, geom):
    S.validate(attrs)
    lengths = sorted(geom["extent_m"])
    row = [int(attrs["材质"] == m) for m in S.MATERIALS]
    row += [S.VALUES[attrs[f]] for f in S.FLAGS]
    row += [grade["grade"], grade["confidence"], math.log(geom["mass_kg"]), *map(math.log, lengths)]
    if len(row) != len(COLUMNS) or not all(map(math.isfinite, row)):
        raise ValueError("视觉或几何输入不完整")
    return row


def measurement(row):
    kind = row["mu_kind"]
    if kind not in ("paired_candidate", "single_trial", "index_sliding"):
        return None, "非本件实测"
    info = K.read(Path(row["settings"]))["identification"]["contact_index"]
    if info["kind"] != kind:
        raise ValueError(row["id"])
    if kind == "index_sliding":
        if not info["measured_on_this_specimen"]:
            return None, "未确认当前状态"
        mu, quality = info["mu"], info["quality"]
    else:
        mu, quality = info["value"], info["evidence"]
    if not (mu > 0 and math.isclose(mu, float(row["mu_used"]), abs_tol=1e-7)):
        raise ValueError(f"记录与清单不符 {row['id']}")
    return mu, quality


def inputs():
    attrs, grades, geom = [K.read(SOURCE / f"{k}.json") for k in ("attributes", "grades5", "features")]
    items = D.catalog()
    with D.TABLE.open(encoding="utf-8-sig") as f:
        table = {r["id"]: r for r in csv.DictReader(f)}
    rows, x = {}, {}
    for split, ids in B.groups().items():
        for o in ids:
            r = table[items[o]["dataset_id"]]
            mu, quality = measurement(r)
            rows[o] = dict(
                id=o,
                name=r["name"],
                split=split,
                material=attrs[o]["材质"],
                kind=r["mu_kind"],
                quality=quality,
                measured=mu,
            )
            x[o] = features(attrs[o], grades[o], geom[o])
    groups = {
        s: [o for o, r in rows.items() if r["split"] == s and r["measured"] is not None]
        for s in ("train", "test")
    }
    if len(rows) != 99 or [len(groups[s]) for s in ("train", "test")] != [36, 16]:
        raise ValueError("清单或测量记录发生变化，请复核划分")
    return rows, x, groups


def fit_predict(x, labels, targets, *, columns=COLUMNS):
    # 每折独立标准化。训练物体中不变的列不参与预测。
    def matrix(ids):
        return torch.tensor([x[o] for o in ids], device="cuda:0", dtype=torch.float64)

    a = matrix(labels)
    y = torch.tensor(list(labels.values()), device=a.device, dtype=a.dtype).log()
    center = a.mean(0)
    scale = a.std(0, unbiased=False)
    keep = scale > 1e-10
    z = (a[:, keep] - center[keep]) / scale[keep]
    reg = ALPHA * torch.eye(z.shape[1], device=a.device, dtype=a.dtype)
    w = torch.zeros_like(center)
    w[keep] = torch.linalg.solve(z.T @ z + reg, z.T @ (y - y.mean())) / scale[keep]
    bias = y.mean() - center @ w
    pred = (matrix(targets) @ w + bias).exp().tolist()
    if not all(math.isfinite(p) and p > 0 for p in pred):
        raise ValueError("预测值无效")
    return dict(zip(targets, pred)), dict(log_intercept=bias.item(), weights=dict(zip(columns, w.tolist())))


def predict(x, train, *, columns=COLUMNS):
    gpu = P.require_5090()
    other = [o for o in x if o not in train]
    pred, model = fit_predict(x, train, other, columns=columns)
    ref = dict.fromkeys(other, median(train.values()))
    for o in train:
        fold = {k: v for k, v in train.items() if k != o}
        p, _ = fit_predict(x, fold, [o], columns=columns)
        pred.update(p)
        ref[o] = median(fold.values())
    return pred, ref, dict(model, gpu=gpu, alpha=ALPHA, train=list(train))


def metrics(rows, key):
    errors = [abs(r[key] - r["measured"]) for r in rows]
    ratios = [r[key] / r["measured"] for r in rows]
    return dict(
        n=len(rows),
        mae=mean(errors),
        factor=math.exp(mean(abs(math.log(v)) for v in ratios)),
        over_1_5x=sum(v >= 1.5 for v in ratios),
    )


def main():
    P.require_5090()
    rows, x, groups = inputs()
    train = {o: rows[o]["measured"] for o in groups["train"]}
    pred, ref, model = predict(x, train)
    report(OUT, rows, groups, pred, ref, model)


def report(out, rows, groups, pred, ref, model, comparisons=()):
    train = groups["train"]
    for o, r in rows.items():
        r.update(
            mode="loo" if o in train else "frozen",
            predicted=pred[o],
            train_median=ref[o],
            fixed08=0.8,
            fixed05=0.5,
            ratio=pred[o] / r["measured"] if r["measured"] else None,
        )
    test = [rows[o] for o in groups["test"]]
    subsets = {
        "测试": test,
        "测试中重复测量": [r for r in test if r["quality"] == "repeat"],
        "训练逐件留一": [rows[o] for o in train],
    }
    summary = {}
    lines = ["滑动接触系数预测，按物体等权。主指标为测试集平均绝对误差。", "分组 方法 件数 平均绝对误差 平均误差倍数(几何平均) 高估至少50%的件数"]
    for tag, subset in subsets.items():
        summary[tag] = {}
        for key in ("predicted", *comparisons, "train_median", "fixed08", "fixed05"):
            m = metrics(subset, key)
            summary[tag][key] = m
            lines.append(f"{tag} {key} {m['n']} {m['mae']:.4f} {m['factor']:.3f} {m['over_1_5x']}")
    lines.append("测试物体 按预测/实测从高到低排列")
    for r in sorted(test, key=lambda r: r["ratio"], reverse=True):
        lines.append(
            f"{r['name']} {r['quality']} 实测 {r['measured']:.3f} 预测 {r['predicted']:.3f} 比值 {r['ratio']:.2f}"
        )
    out.mkdir(parents=True, exist_ok=True)
    K.save(out / "model.json", model)
    K.save(out / "metrics.json", summary)
    with (out / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
