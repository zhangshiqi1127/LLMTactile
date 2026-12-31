"""从记录重算判据，按相同物体和摆放配对，置信区间按物体重采样。"""

import csv
import numpy as np
from .protocol import L, N, ROOT, SEED, summarize, verify_assets

METHODS = {"ours": "GentleDexGrasp", "rdg": "RobustDexGrasp 适配版", "rdg_d": "适配版加损伤惩罚"}
FIELDS = ["held", "safe", "damaged", "lost_hold", "peak_N", "sustained_N", "valid"]


def recompute(dest, old, method):
    with np.load(dest / "five.npz", allow_pickle=False) as raw:
        if method != "ours":
            return summarize(
                raw["forces"],
                [r["threshold_N"] for r in old],
                raw["gap"],
                raw["support"],
                np.array([r["valid"] for r in old]),
            )
        out = []
        for i, r in enumerate(old):
            row = summarize(
                raw[f"f{i}"][:, None],
                [r["threshold_N"]],
                raw[f"gap{i}"][:, None],
                raw[f"support{i}"][:, None],
                np.ones(1, bool),
            )[0]
            out.append(dict(row, layout=i))
        return out


def load(method):
    ids = L.data.split()["test"]
    orig = L.K.read(L.ROOT / "eval/full_test/results.json")["records"]
    ref = {(r["object"], r["layout"]): r["attempts"][0]["threshold_N"] for r in orig}
    base = ROOT / "ours" if method == "ours" else ROOT / method / "test"
    all_rows = []
    for oid in ids:
        dest = base / oid
        score = L.K.read(dest / "score.json")
        rows = score["rows"]
        if (
            score["oid"] != oid
            or score["seed"] != SEED
            or score["key"] != L.K.read(L.plan_path(oid, SEED))["key"]
            or [r["layout"] for r in rows] != list(range(N))
            or any(r["threshold_N"] != ref[oid, r["layout"]] for r in rows)
        ):
            raise ValueError(f"{method}/{oid} 对应摆放或阈值不符")
        if method != "ours" and score["sha"] != L.K.read(ROOT / method / "student/frozen.json")["sha"]:
            raise ValueError(f"{method} 混用权重")
        if recompute(dest, rows, method) != rows:
            raise ValueError(f"{method}/{oid} 无法重算")
        all_rows.append([[r[k] for k in FIELDS] for r in rows])
    return np.asarray(all_rows, float)


def interval(paired):
    diff = paired.mean(1)
    resample = np.random.default_rng(81408).choice(diff, size=(10000, len(diff)), replace=True)
    return 100 * np.array([diff.mean(), *np.quantile(resample.mean(1), [0.025, 0.975])])


def report():
    verify_assets()
    ids = L.data.split()["test"]
    seen = set(L.K.read(L.data.SPLIT)["test_seen_in_hundred_a_train"])
    catalog = L.data.catalog()
    arrays = {m: load(m) for m in METHODS}
    masks = {
        "全部测试物体": np.ones(len(ids), bool),
        "未参加早期训练": np.array([o not in seen for o in ids]),
    }
    for name, key in [
        ("质量", "mass_kg"),
        ("滑动摩擦系数", "mu"),
        ("最大尺寸", "bbox_mm"),
        ("损伤阈值下限", "damage_N"),
    ]:
        values = np.array([catalog[o][key] for o in ids])
        if key == "bbox_mm":
            values = values.max(1)
        if key == "damage_N":
            values = values[:, 0]
        cut = np.median(values)
        masks[f"{name} ≤ {cut:.4g}"] = values <= cut
        masks[f"{name} > {cut:.4g}"] = values > cut
    lines = [
        "# RDG-J 首抓对比",
        "",
        "59 件训练，39 件测试，每件 24 个摆放。软体按刚体仿真。五指逐指判损，保持掉落只统计提起末合格、保持期失去判据的回合，包含碰支座和短时失联。峰值和持续力为每回合五指最大值的平均。无效动作计失败。",
        "",
        "| 组别 | 方法 | 回合 | 拿稳 | 无损拿稳 | 损伤 | 保持期失效 | 峰值 N | 持续 N |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, mask in masks.items():
        for method, a in arrays.items():
            x = a[mask].reshape(-1, len(FIELDS))
            if len(x) == 0:
                continue
            cells = [f"{int(v.sum())} ({v.mean():.2%})" for v in x.T[:4]]
            lines.append(
                f"| {name} | {METHODS[method]} | {len(x)} | "
                + " | ".join(cells)
                + f" | {x[:,4].mean():.2f} | {x[:,5].mean():.2f} |"
            )
    lines.extend(["", "按物体配对重采样一万次，报告无损拿稳率差值及 95% 区间。区间仅反映物体抽样差异。"])
    for name, mask in list(masks.items())[:2]:
        for m in ["rdg", "rdg_d"]:
            d, lo, hi = interval(arrays["ours"][mask, :, 1] - arrays[m][mask, :, 1])
            lines.append(
                f"- {name}，GentleDexGrasp 减去 {METHODS[m]} 为 {d:+.2f} 个百分点，区间 [{lo:.2f}, {hi:.2f}]。"
            )
    for m in ["rdg", "rdg_d"]:
        for stage in ["teacher", "student"]:
            rec = L.K.read(ROOT / m / stage / "frozen.json")
            lines.append(
                f"- {METHODS[m]} {stage} 共 {rec['episodes']} 回合、{rec['samples']} 有效步，训练含验证 {rec['elapsed']/3600:.2f} 小时，选第 {rec['best_step']} 轮。"
            )
    lines.extend(["", "本地原始记录位于 outputs/risk_mvp/robustdexgrasp。各方法的触觉和先验信息不同。"])
    with (ROOT / "by_object.csv").open("w", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["物体", "名称", "方法", *FIELDS])
        for i, oid in enumerate(ids):
            for m, a in arrays.items():
                writer.writerow([oid, catalog[oid]["name"], m, *a[i].mean(0)])
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()
