"""Small, offline evidence models for the release. No optimization on robot rollouts."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAPPING = "docs/dataset_48_contact_friction_mapping_v1.json"
OBS = "dataset_release/52/observations.json"
REVIEW_FILE = "dataset_release/52/damage_evidence.json"


def read(path):
    return json.loads((ROOT / path).read_text())


def span(vals):
    return [float(min(vals)), float(max(vals))] if len(vals) else None


def contact_stats(values):
    """The unit is an independent contact group, not a frame."""
    v = np.asarray(values, float)
    if not len(v):
        return None
    if not (np.isfinite(v) & (v > 0)).all():
        raise ValueError("滑动组无效")
    center = float(np.median(v))
    out = {
        "n": len(v),
        "median": center,
        "span": span(v),
        "mad": float(np.median(abs(v - center))) if len(v) > 1 else None,
    }
    if len(v) >= 3:
        predictions = np.array([np.median(np.delete(v, k)) for k in range(len(v))])
        out.update(
            drop_one_span=span(predictions),
            group_loo_mae=float(np.mean(abs(predictions - v))),
        )
    return out


def friction_trials(slide, batches):
    """Only form sensitivity statistics within the selected protocol."""
    groups = defaultdict(list)
    loads = []
    for x in batches:
        groups[x["dataset"]].append(x["mu"])
        if x["resultant_N"] is not None:
            loads.append(x["resultant_N"])
    out = {
        "source": OBS,
        "per_record": {ds: contact_stats(v) for ds, v in groups.items()},
        "resultant_span_N": span(loads),
    }
    if slide["kind"] in ("paired_candidate", "single_trial"):
        m = contact_stats([x["mu"] for x in batches])
        if (
            not m
            or not np.isclose(
                m["median"],
                slide.get("contact_review", {}).get("raw_mu", slide["value"]),
            )
            or m["n"] != slide["groups"]
        ):
            raise ValueError("摩擦统计与原始记录不一致")
        check = slide.get("contact_review") or {}
        expected = check.get("paired_median_mu") if check.get("adopt") else m["median"]
        if not np.isclose(slide["value"], expected):
            raise ValueError("采用值与摩擦筛选不一致")
        out["selected"] = m
    return out


def press_trace(row):
    """Empirical system response. Never use a test cycle to choose common support."""
    cycles = row["cycles"]
    out = {
        "source": OBS,
        "rate_mm_s": row["rate_mm_s"],
        "cycle_peak_N": [x["peak_N"] for x in cycles],
        "note": "腕力与指端的加载支路，含机械手及支撑行程。峰值未标注损伤。",
    }
    curves = [dict(c["first_crossing_N_mm"]) for c in cycles if c["role"] == "fit"]
    if len(curves) < 2:
        return out
    grid = sorted(set.intersection(*(set(x) for x in curves)))
    if len(grid) < 3:
        return out

    def align(x):
        return [x[f] - x[grid[0]] for f in grid]

    train = np.array([align(c) for c in curves])
    mean = train.mean(0)
    out.update(
        load_N=grid,
        fit_mean_travel_mm=mean.round(6).tolist(),
        fit_span_travel_mm=np.ptp(train, axis=0).round(6).tolist(),
    )
    if grid[0] == 1 and 3 in grid and mean[grid.index(3)] > 0:
        out["secant_1_to_3_N_mm"] = float(2 / mean[grid.index(3)])
    for c in cycles:
        if c["role"] != "test":
            continue
        test = dict(c["first_crossing_N_mm"])
        valid = [j for j, f in enumerate(grid) if f in test and j]
        if grid[0] in test and valid:
            err = [abs(test[grid[j]] - test[grid[0]] - mean[j]) for j in valid]
            out.update(
                repeat_mae_mm=float(np.mean(err)),
                repeat_n=len(err),
                repeat_max_N=grid[valid[-1]],
            )
    return out


def bounded_fit(f, base):
    """Minimize the worst training MSE over two endpoint hand-compliance assumptions."""
    load, hand, train = (
        np.array(f[k], float) for k in ("load_N", "hand_mm", "train_mm")
    )
    if (
        load.ndim != 1
        or load.size < 2
        or train.shape != (2, len(load))
        or hand.shape != load.shape
        or not np.isfinite(load).all()
        or not np.isfinite(train).all()
        or not np.isfinite(hand).all()
        or np.any(np.diff(load) <= 0)
        or load[0] < 0
        or not np.isfinite(base)
        or base <= 0
    ):
        raise ValueError("按压记录无效")
    shell = "unit_compliance_mm_N_at_1MPa" in f
    grid = np.geomspace(2e6, 2e9, 1001) if shell else np.geomspace(2e3, 2e6, 1001)
    grid = np.unique(np.append(grid, base))
    if shell:
        mm = f["unit_compliance_mm_N_at_1MPa"] * load * 1e6 / grid[:, None]
    else:
        d, fn = np.vstack(([0.0, 0.0], np.asarray(f["unit_curve_mm_N_per_MPa"]))).T
        if not np.all(np.diff(fn) > 0):
            raise ValueError("反力曲线非单调")
        grid = grid[grid * fn[-1] / 1e6 >= load[-1]]
        if base not in grid:
            raise ValueError("标称模量不覆盖载荷范围")
        mm = np.interp(load * 1e6 / grid[:, None], fn, d)
    mm -= mm[:, :1].copy()
    estimates = mm[:, None, :] + np.array([0.0, 1.0])[None, :, None] * hand
    residual = estimates[:, :, None, 1:] - train[:, 1:]
    mse = (residual**2).mean((2, 3))
    pick = int(mse.max(1).argmin())
    old = int(np.where(grid == base)[0][0])
    # Read the third cycle only after fixing the candidate.
    test = np.array(f["test_mm"], float)
    if test.shape != load.shape or not np.isfinite(test).all():
        raise ValueError("第三轮按压记录无效")
    mae = np.abs(estimates[:, :, 1:] - test[1:]).mean(2)
    return {
        "original_Pa": base,
        "candidate_Pa": float(grid[pick]),
        "at_limit": pick in (0, len(grid) - 1),
        "train_worst_rmse_mm": [float(np.sqrt(mse[k].max())) for k in [old, pick]],
        "original_check_mae_mm": mae[old].tolist(),
        "candidate_check_mae_mm": mae[pick].tolist(),
        "original_mm": estimates[old, 1].tolist(),
        "candidate_mm": estimates[pick, 1].tolist(),
        "correction_order": ["none", "shared"],
        "load_N": load.tolist(),
        "check_mm": test.tolist(),
    }


def material_analysis(f, base, history):
    alt = bounded_fit(f, base)
    before = np.array(alt["original_check_mae_mm"])
    after = np.array(alt["candidate_check_mae_mm"])
    # Third repetition is a selection check, never an independent test.
    use = (
        not history
        and not alt["at_limit"]
        and (after < before).all()
        and after.max() <= 0.9 * before.max()
    )
    alt["adopt"] = bool(use)
    alt["history_dependent"] = history
    e = [
        base,
        f["uncorrected_E_Pa"],
        alt["candidate_Pa"],
        *f.get("without_control_Pa", {}).values(),
    ]
    for x in f.get("shell_sensitivity", []) + f.get("nu_sensitivity", []):
        if not x.get("at_limit"):
            e.append(x["E_candidate_Pa"])
    for x in f.get("cycle_travel", []):
        if x["role"] == "fit" and not x["at_limit"] and x.get("single_E_Pa"):
            e.append(x["single_E_Pa"])
    alt["sensitivity_Pa"] = span(e)
    alt["nu_checks"] = [
        x
        for x in f.get("shell_sensitivity", []) + f.get("nu_sensitivity", [])
        if "nu" in x
    ]
    alt["failed_nu_checks"] = f.get("failed_nu_sensitivity", [])
    alt["note"] = (
        "先用两轮拟合，比较不扣除与扣除共享参考的最坏均方误差。第三轮两端均改善且最坏 MAE 至少降低 10% 才采用。跨度是敏感性，非置信区间。"
    )
    return alt


def damage_review(i, p, records, events, trace):
    src = p["damage_force_N"]
    evidence = records.get(i, {})
    out = {
        "criterion": evidence.get("criterion", src["criterion"]),
        "source": src["source"],
        "basis": "scenario",
        "measured": False,
        "original_N": src["value"],
        "notes": evidence.get("note", src["note"])
        .removeprefix("按用户要求")
        .replace("；", "。"),
        "literature": evidence.get("literature", []),
    }
    if out["literature"]:
        out["basis"] = "context_only"
    if i in events:
        event = events[i]
        out.update(
            basis=event["outcome"],
            fps=event["fps"],
            event_frame=event["event"],
            three_frame_single_digit_N={
                k: event[k]["three_frame_N"]
                for k in ["earlier", "preceding", "transition"]
            },
        )
    if i == "phone_mini_bread":
        out["basis"] = "suspected_set"
    if i == "ext_001_mushroom":
        out["basis"] = "class_test"
    if trace:
        out["press_peak_N"] = trace["cycle_peak_N"]
    if "range_N" in evidence:
        out["basis"] = evidence.get("basis", "literature_scenario")
        out["source"] = REVIEW_FILE
    out["range_N"] = evidence.get("range_N", src["value"])
    return out
