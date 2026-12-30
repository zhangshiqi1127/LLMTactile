"""bodex-B。复用 bodex-A 的候选和原始结果，只执行新版选姿，按原摆放配对。"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from risk_mvp.frontend import bodex_a as A, bodex_xhand as X, censor_k as K

OUT = Path("outputs/risk_mvp/bodex_B")
# 5090 上传的原始候选（7d77fc40）。不依赖临时回传目录长期保留。
CANDIDATES = {
    "ph_apple": "cfcb6dbb786c58c4e1f040c25c8cb7627d673471a9a4c4ef44afcead504b3b25",
    "ph_coffee_box": "a4282f6a20dcf8d52341759f7c9e8db2670ed5cda75aabb0ceba7ca85e1a5789",
    "h_glue_stick": "4f40f7c987d68ba335cdfd346fd2798f5602e46dec7c2348f6c37e2e9b6b61ac",
}
LABELS = dict(
    held="拿稳",
    table="碰桌",
    broke="压坏",
    no_plan="无解",
    pre_touch="提前触物",
    lost_close="合拢失联",
    never_touched="未接触",
    lost_lift="提起失联",
    lost_hold="保持失联",
    no_lift="未提起",
    ik_unreachable="不可达",
)


def records(path, oid):
    data = K.read(path / "results.json")
    rows = data["records"]
    if (
        data["seed"] != 7001
        or data["split"] != "train"
        or [(r["object"], r["layout"]) for r in rows] != [(oid, i) for i in range(3)]
    ):
        raise ValueError(f"{path} 物体、摆放或种子不符")
    for row in rows:
        count = int(row["first"] != "no_plan")
        if len(row["attempts"]) != count or row["n_attempts"] != count:
            raise ValueError(f"{path} 首抓次数不符")
    return rows


def baseline():
    if set(A.CASES) != set(CANDIDATES) or not set(A.CASES) <= set(X.dataset99.split()["train"]):
        raise ValueError("只允许原三件训练物体")
    old = {}
    for oid, mode in A.CASES.items():
        root = A.folder(oid).parent
        candidates = root / "candidates.npz"
        if K.digest(candidates) != CANDIDATES[oid]:
            raise ValueError(f"{oid} 候选与 bodex-A 回传不符，停止，不重新求解")
        with np.load(candidates, allow_pickle=False) as z:
            if z["poses"].shape != (3, 50, 2, 19) or z["revision"].item() != X.backend.REV:
                raise ValueError(f"{oid} 候选数量或版本不符")
        config = K.read(root / "protocol.json")
        inputs = K.read(root / "inputs.json")
        if config["mode"] != mode or inputs["mode"] != mode or inputs["seed"] != A.SEED:
            raise ValueError(f"{oid} 手型或候选种子不符")
        old[oid] = records(root, oid)
    if Counter(r["first"] for rows in old.values() for r in rows) != Counter(
        held=1, table=4, broke=3, lost_close=1
    ):
        raise ValueError("旧结果与 bodex-A 回传不符，停止，不能补跑旧组")
    return old


def paired(oid, before):
    path = A.folder(oid)
    a = K.read(path.parent / "protocol.json")
    b = K.read(path / "protocol.json")
    if any(b.get(k) != v for k, v in a.items() if k != "script"):
        raise ValueError(f"{oid} 两次评测配置不一致")
    after = records(path, oid)
    for old, new in zip(before, after, strict=True):
        if any(old[k] != new[k] for k in ("object", "layout", "yaw_deg", "mu", "mass_factor")):
            raise ValueError(f"{oid} 摆放或物理条件不一致")
        if new["attempts"] and old["attempts"][0]["threshold_N"] != new["attempts"][0]["threshold_N"]:
            raise ValueError(f"{oid} 损伤阈值不一致")
    return after


def describe(row):
    label = LABELS.get(row["first"], row["first"])
    if not row["attempts"]:
        return f"— | {label} | —"
    t = row["attempts"][0]
    return f"{t['plan']['index']} | {label} | {t['table_N_before_close']:.2f}"


def report(old):
    items = X.D.catalog()
    overview, details = [], []
    all_a, all_b = [], []
    for oid, before in old.items():
        after = paired(oid, before)
        name = items[oid]["name"]
        all_a.extend(before)
        all_b.extend(after)
        overview.append((name, before, after))
        for a, b in zip(before, after, strict=True):
            details.append(f"| {name} {a['layout'] + 1} | {describe(a)} | {describe(b)} |")

    a, b = (Counter(r["first"] for r in group) for group in (all_a, all_b))
    n = len(all_a)
    formerly_table = Counter(y["first"] for x, y in zip(all_a, all_b, strict=True) if x["first"] == "table")
    transitions = "、".join(f"{LABELS.get(k, k)} {v} 次" for k, v in formerly_table.items())
    lines = [
        "# bodex-B · 同一批候选的首抓对比",
        "",
        f"无损拿稳 {a['held']}/{n}（{100*a['held']/n:.1f}%）→ {b['held']}/{n}（{100*b['held']/n:.1f}%），"
        f"变化 {100*(b['held']-a['held'])/n:+.1f} 个百分点。",
        f"原先碰桌失败的 {a['table']} 次，B 的结果为{transitions}。",
        "",
        "3 件训练物体，各 3 个原摆放，复用 450 个候选。A 直接读旧结果，B 仅改选姿。每个摆放最多首抓一次，无解计失败。",
        "",
        "| 物体 | 拿稳 A→B | 碰桌失败 A→B | 压坏 A→B | 无解 A→B |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, before, after in [*overview, ("合计", all_a, all_b)]:
        counts = [Counter(r["first"] for r in rows) for rows in (before, after)]
        cells = [f"{counts[0][k]} → {counts[1][k]}" for k in ("held", "table", "broke", "no_plan")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "摆放从 1 编号，候选沿用原文件从 0 编号。碰桌失败按首抓主因统计，另列合拢前机器人与桌面的接触力。",
            "",
            "| 物体与摆放 | A 候选 | A 结果 | A 桌面力 N | B 候选 | B 结果 | B 桌面力 N |",
            "|---|---:|---|---:|---:|---|---:|",
            *details,
            "",
            "5090 明细在 `outputs/risk_mvp/bodex_xhand/<手型>/<物体>/7001_3/`，新版在同目录的 `screened/`。",
        ]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["run", "report"])
    parser.add_argument("--jobs", type=int, choices=[1, 2, 3], default=3)
    args = parser.parse_args()
    old = baseline()
    if args.cmd == "run":
        print(X.D.P.require_5090(), "已核对 450 个原候选和 9 条旧记录，仅执行新版。", flush=True)
        A.run_workers(OUT, args.jobs)
    report(old)


if __name__ == "__main__":
    main()
