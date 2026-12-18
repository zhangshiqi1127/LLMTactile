"""Release checks on predictions already committed to disk. No parameter selection."""

from collections import defaultdict

import numpy as np

from .assets import digest
from .records import write


def evaluate(o, engine, part="check"):
    grouped = defaultdict(lambda: defaultdict(list))
    for t in o["trials"]:
        c = o["clips"][t["clip"]]
        if c["part"] != part or t["shift"] != [0, 0]:
            continue
        v = t[engine]
        ok = np.asarray(c["reliable"], bool)
        ok[0] = False
        sim, obs = np.asarray(v["forces"]), np.asarray(c["loaded"])
        gap = t.get("gap_error_mm")
        load_err = abs(sim - obs)[ok]
        peak = (
            abs(np.log1p(sim[ok].max()) - np.log1p(obs[ok].max()))
            if ok.any()
            else np.nan
        )
        grouped[t["kind"]][tuple(c["group"])].append(
            [
                float(c["observed_lift"] != v["lifted"]),
                v["mae_mm"],
                v["load_log_mae"],
                peak,
                load_err.mean() if ok.any() else np.nan,
                gap,
                t["grip_joint_mae_rad"],
            ]
        )
    stats = {}
    names = [
        "miss",
        "height_mm",
        "load_log",
        "peak_log",
        "force_mae_N",
        "gap_mm",
        "angle_rad",
    ]
    for kind, groups in grouped.items():
        metrics = np.mean(
            [np.mean(np.asarray(x, float), axis=0) for x in groups.values()], axis=0
        )
        stats[kind] = {
            k: (float(v) if np.isfinite(v) else None)
            for k, v in zip(names, metrics, strict=True)
        }
    return stats


def review(out, lock, objects, engine):
    if digest(out / "search.json") != lock["trials"]:
        raise ValueError("驱动搜索记录改变")
    comparisons = lock["acceptance"]
    rows = []
    for o in objects:
        results = evaluate(o, engine)
        decisions = []
        for a, b in comparisons["comparisons"]:
            if a not in results or b not in results:
                decisions.append({"from": a, "to": b, "status": "missing"})
                continue
            failed = []
            for k in comparisons["no_regression"]:
                x, y = results[a][k], results[b][k]
                if x is None or y is None or y > x + 1e-6:
                    failed.append(k)
            decisions.append(
                {
                    "from": a,
                    "to": b,
                    "status": "regressed" if failed else "no_regression",
                    "failed": failed,
                }
            )
        rows.append(
            {
                "name": o["name"],
                "split": o["split"],
                "groups": len(
                    {tuple(c["group"]) for c in o["clips"] if c["part"] == "check"}
                ),
                "fit": evaluate(o, engine, "fit"),
                "check": results,
                "decisions": decisions,
                "revised_fit": {
                    k: o["refit"][k]
                    for k in ["mu", "E_Pa", "boundary", "mu_range", "E_range"]
                }
                if o["refit"]
                else None,
            }
        )
    write(
        out / "review.json",
        {
            "engine": engine,
            "parent": digest(out / "freeze.json"),
            "objects": rows,
            "promoted": False,
        },
    )
