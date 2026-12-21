"""Same-finger indentation. Keep the last loading out of all parameter fitting."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

from risk_mvp.real.tactile import FINGERS

from . import press_reference as reference
from .assets import digest, geometry, positive
from .friction import indexed
from .press import CONFIG, capture
from .press_fem import template
from .press_fit import crossing
from .records import INBOX, RECORD, ROOT, item_name, read, resolve

GRID = np.arange(0.5, 7.51, 0.5)
MODULI = np.geomspace(0.01, 2.0, 401)  # MPa


def branch(x, y):
    """Monotone force vs displacement. Keep flat force plateaus intact."""
    x, y = reference.lookup(np.asarray(x), np.asarray(y))
    a = crossing(y, x, 2.0)[0]
    b = crossing(y, x, 8.0)[0]
    keep = x > a
    return {
        "at_2N_mm": float(a),
        "travel_mm": float(b - a),
        "xy": np.c_[np.r_[0.0, x[keep] - a], np.r_[2.0, y[keep]]].tolist(),
    }


def sample(curve):
    x, y = np.asarray(curve["xy"]).T
    if x[-1] < GRID[-1]:
        raise ValueError("实测按压未覆盖评价行程，拒绝外推")
    return np.interp(GRID, x, y)


def observed(tr, steps, start, zero):
    # End at the first complete dwell above 8 N, never use a reversal or halt.
    _, end = crossing(
        np.array([r["wrist_N"][2] - zero[2] for r in steps]), np.arange(len(steps)), 8.0
    )
    cuts = steps[: end + 1]
    ix = (tr.wt > start) & (tr.wt <= cuts[-1]["time_s"])
    if ix.sum() < 5 or np.max(np.diff(tr.wt[ix])) > 0.18:
        raise ValueError("加载期间腕力采样中断")
    force = median_filter(tr.w[ix, 2] - zero[2], size=3)
    x = tr.tips[ix, 0]
    loads = np.array([s["wrist_N"] for s in cuts]) - zero
    shared = loads[(loads[:, 2] >= 2) & (loads[:, 2] <= 8)]
    if not len(shared):
        raise ValueError("2 至 8 N 内没有停留观测")
    return {
        "median_tangent_ratio": float(
            np.median(np.linalg.norm(shared[:, :2], axis=1) / shared[:, 2])
        ),
        "end_s": cuts[-1]["time_s"],
        "n_samples": int(ix.sum()),
        "motion": branch(x, force),
        "stops": branch(
            [s["tip_mm"] for s in cuts], [s["wrist_N"][2] - zero[2] for s in cuts]
        ),
        "single_sample_stops": sum(s["samples"] == 1 for s in cuts),
        "clipped_stops": sum(s["clipped"] for s in cuts),
        "gap_at_8N_N": float(cuts[-1]["wrist_N"][2] - cuts[-2]["wrist_N"][2]),
    }


def load_reference(cfg, hashes):
    name = item_name(cfg["reference"])
    root = RECORD / "press" / name
    path = CONFIG / (name + ".json")
    rc = read(path)
    info, sizes = indexed(root, "press")
    if (
        rc["dataset"] != name
        or rc.get("mode") != "rigid_reference"
        or sorted(r["episode"] for r in rc["episodes"]) != sorted(sizes)
    ):
        raise ValueError("硬平面标注无效")
    for p in (
        path,
        root / "experiment.json",
        root / "meta/info.json",
        root / "meta/episodes.jsonl",
    ):
        hashes[str(p.relative_to(ROOT))] = digest(p)
    k = cfg["reference_episode"]
    if k not in sizes:
        raise ValueError("指定的硬平面参考不存在")
    row = next(r for r in rc["episodes"] if r["episode"] == k)
    tr = capture(root, rc, row, info, sizes[k])
    rec, _ = reference.evaluate(tr, rc, row, hashes)
    valid = [s for s in tr.steps if s["status"] == "used"]
    if len(tr.meta["cycle_starts_s"]) != 1:
        raise ValueError("每条硬平面参考应只有一次加载")
    obs = observed(tr, valid, tr.first, rec["summary"]["zero_N"])
    rec.update(dataset=name, observed=obs, step_mm=step_size(tr.moves))
    return rec


def step_size(moves):
    sizes = {float(m["step_mm"]) for m in moves if m["event"] == "e"}
    if len(sizes) != 1:
        raise ValueError("需要固定步长")
    return sizes.pop()


def cycles(tr, row, ref):
    starts = tr.meta["cycle_starts_s"]
    if len(starts) != row["cycles"] or len(starts) < 3:
        raise ValueError("请检查 cycles，至少需要两轮拟合和一轮留出")
    if len(row["fingers"]) != 1 or row["fingers"] != ref["fingers"]:
        raise ValueError("需要与硬平面相同的单指")
    v = reference.speed(tr.moves)
    if (
        v is None
        or v != ref["summary"]["rate_mm_s"]
        or step_size(tr.moves) != ref["step_mm"]
    ):
        raise ValueError("速度或步长不同，拒绝迁移")
    j = FINGERS.index(row["fingers"][0])
    base = reference.orientations(np.array([ref["initial_q"]]), j)[0]
    rows = []
    values = np.c_[
        tr.w[:, 2], tr.tips[:, 0], tr.force[np.searchsorted(tr.t, tr.ft), j, 2]
    ]
    for k, start in enumerate(starts, 1):
        free = (tr.wt > start - 0.85) & (tr.wt < start - 0.05)
        if free.sum() < 6 or np.ptp(tr.arm[free]) > 0.5 or tr.w[free, 2].std() > 0.4:
            raise ValueError(f"第 {k} 轮缺少稳定的起始段")
        zero = np.median(tr.w[free], axis=0)
        if abs(zero[2] - tr.meta["wrist_zero_N"][2]) > 0.6:
            raise ValueError(f"第 {k} 轮可能未卸载，不能置零")
        R = reference.orientations(np.median(tr.q[free], 0)[None], j)[0]
        gap = float(np.degrees(Rotation.from_matrix(R @ base.T).magnitude()))
        if gap > 5:
            raise ValueError("与硬平面初始指姿相差超过 5°")
        steps = [s for s in tr.steps if s["cycle"] == k and s["phase"] == "load"]
        obs = observed(tr, steps, start, zero)
        hf = (tr.t > start) & (tr.t <= obs["end_s"])
        counts = (tr.raw[hf, :, :, 2] > 0).sum(2)
        touches = (counts >= 3) & (tr.force[hf, :, 2] >= 0.5)
        if (
            reference.sustained(tr.t[hf], touches[:, j]) is None
            or np.delete(touches, j, axis=1).any()
        ):
            raise ValueError(f"第 {k} 轮单指接触未确认")
        for s in steps:
            s["Fz_N"] = float(s["wrist_N"][2] - zero[2])
        ix = (tr.wt >= (start - 0.85 if k > 1 else -np.inf)) & (
            tr.wt < (starts[k] - 0.85 if k < len(starts) else np.inf)
        )
        values[ix, 0] -= zero[2]
        rows.append(
            {
                **obs,
                "cycle": k,
                "role": "fit" if k < len(starts) else "test",
                "start_s": start,
                "zero_N": zero.tolist(),
                "zero_std_N": float(tr.w[free, 2].std()),
                "orientation_gap_deg": gap,
            }
        )
    return rows, values


def predict(curve, modulus, table=None, grid=GRID):
    """Add apparent reference travel in series at equal load, then predict force.
    Keep both ends of any flat reference segment. Reject unsupported trials.
    """
    d, f = np.vstack(([0.0, 0.0], np.asarray(curve)[:, :2])).T
    f = f * modulus
    if f[-1] <= 2:
        return None
    anchor = np.interp(2.0, f, d)
    if table is None:
        if grid[-1] > d[-1] - anchor:
            return None
        return np.interp(grid + anchor, d, f)
    travel, load = np.asarray(table).T
    limit = min(f[-1], load[-1])
    extra = f[(f > 2) & (f <= limit) & ~np.isin(f, load)]
    ok = load <= limit
    x = np.r_[travel[ok], np.interp(extra, load, travel)]
    y = np.r_[load[ok], extra]
    i = x.argsort()
    x = x[i] + np.interp(y[i], f, d) - anchor
    if x[-1] < grid[-1]:
        return None
    return np.interp(grid, x, y[i])


def estimate(curve, train, table):
    """Only the calibration partition is visible here. Weight each cycle equally."""
    trials = []
    for e in MODULI:
        pred = predict(curve, e, table)
        if pred is None:
            continue
        loss = float(np.abs(train - pred).mean())
        trials.append((loss, float(e * 1e6), pred.tolist()))
    if not trials:
        raise ValueError("没有覆盖全部实测行程的模型")
    loss, e, pred = min(trials)
    return {
        "E_candidate_Pa": e,
        "train_mae_N": loss,
        "force_N": pred,
        "boundary": e in (trials[0][1], trials[-1][1]),
        "feasible_Pa": [trials[0][1], trials[-1][1]],
    }


def compare(curve, rows, ref, method="motion", correct=True):
    z = np.array([sample(r[method]) for r in rows])
    fit = estimate(curve, z[:-1], ref[method]["xy"] if correct else None)
    fit["test_mae_N"] = float(np.abs(z[-1] - fit["force_N"]).mean())
    return fit


def extra_travel(curve, ref, load):
    """Diagnostic only. A decrease contradicts a series of monotone springs."""

    def at(branch):
        d, f = np.array(branch["xy"]).T
        return crossing(f, d, load)[0]

    return float(at(curve) - at(ref))


def reversal_check(steps, cycle, ref):
    """Stress-test the 6 to 8 N difference against independent tare shifts.
    These deterministic trials are not a statistical uncertainty interval.
    """

    def variants(stops, sigma):
        x = [s["tip_mm"] for s in stops]
        y = np.array([s["Fz_N"] for s in stops])
        for shift in (-sigma, 0.0, sigma):
            if y[0] + shift < 2 and y.max() + shift >= 8:
                yield branch(x, y + shift)

    load = [
        s
        for s in steps
        if s["cycle"] == cycle["cycle"]
        and s["phase"] == "load"
        and s["time_s"] <= cycle["end_s"]
    ]
    rigid = [
        s
        for s in ref["steps"]
        if s["status"] == "used" and s["time_s"] <= ref["observed"]["end_s"]
    ]
    deltas = [
        extra_travel(a, b, 6.0) - extra_travel(a, b, 8.0)
        for a in variants(load, cycle["zero_std_N"])
        for b in variants(rigid, ref["summary"]["zero_std_N"])
    ]
    if not deltas:
        return None
    return {"n": len(deltas), "min_drop_mm": min(deltas), "max_drop_mm": max(deltas)}


def span_estimate(curve, target):
    d, f = np.vstack(([0.0, 0.0], np.asarray(curve)[:, :2])).T
    es = MODULI[MODULI * f[-1] >= 8.0]
    if target <= 0 or not len(es):
        return None
    spans = np.interp(8 / es, f, d) - np.interp(2 / es, f, d)
    if not min(spans) <= target <= max(spans):
        return None
    return float(es[np.argmin(abs(spans - target))] * 1e6)


def evaluate(tr, cfg, row, hashes):
    name = resolve(row["name"])
    obj = INBOX / name / "object.json"
    meta = read(obj)
    hashes[str(obj.relative_to(ROOT))] = digest(obj)
    if meta.get("body_type") != "soft":
        raise ValueError("仅适用于软体")
    mass = (
        positive(meta["mass_g"], "mass_g") if meta.get("mass_g") is not None else None
    )
    mesh, m = geometry(name)
    ref = load_reference(cfg, hashes)
    rows, values = cycles(tr, row, ref)
    obs = ref["observed"]
    nu = row["nu_assumed"]
    radius = tr.radii[0] * 1000
    print(
        f"{name}  {len(rows)} 轮  {len(rows)-1} 轮拟合／末轮留出  生成压入有限元曲线",
        flush=True,
    )
    model = template(m, nu, radius)
    curve = model["curve"]
    fit = compare(curve, rows, obs)
    uncorrected = compare(curve, rows, obs, correct=False)
    stops = compare(curve, rows, obs, "stops")
    table = obs["stops"]["travel_mm"]
    z = np.array([sample(r["motion"]) for r in rows])
    baseline = z[:-1].mean(axis=0)
    for r, y in zip(rows, z):
        r["observed_N"] = y.tolist()
        r["tare_sensitivity"] = reversal_check(tr.steps, r, ref)
        r["extra_at_5p5N_mm"] = extra_travel(r["stops"], obs["stops"], 5.5)
        r["extra_at_6N_mm"] = extra_travel(r["stops"], obs["stops"], 6.0)
        r["extra_mm"] = r["stops"]["travel_mm"] - table
        r["paired_secant_N_mm"] = 6.0 / r["extra_mm"] if r["extra_mm"] > 0 else None
    mean_extra = np.mean([r["extra_mm"] for r in rows[:-1]])
    sens = []
    for n, offset, p in [
        (0.25, 0.0, 3.0),
        (0.45, 0.0, 3.0),
        (nu, -6.0, 3.0),
        (nu, 6.0, 3.0),
        (nu, 0.0, 6.0),
    ]:
        alt = template(m, n, radius, (offset, 0.0), p)
        trial = estimate(alt["curve"], z[:-1], obs["motion"]["xy"])
        sens.append({"nu": n, "offset_x_mm": offset, "penalty_per_mm": p, **trial})
    summary = {
        "cycles": len(rows),
        "mass_g": mass,
        "density_kg_m3": mass / 1000 / mesh["volume_m3"] if mass else None,
        "nu_assumed": nu,
        "nu": None,
        "E_Pa": None,
        "E_candidate_Pa": fit["E_candidate_Pa"],
        "train_mae_N": fit["train_mae_N"],
        "test_mae_N": fit["test_mae_N"],
        "no_reference_test_mae_N": uncorrected["test_mae_N"],
        "repeat_test_mae_N": float(np.abs(baseline - z[-1]).mean()),
        "table_travel_mm": table,
        "object_mean_extra_mm": float(mean_extra),
        "stops_E_Pa": stops["E_candidate_Pa"],
        "span_E_Pa": span_estimate(curve, mean_extra),
        "confidence": "low",
        "promoted": False,
        "issues": [
            "同一记录内留出",
            "仅一次硬平面加载",
            "硬平面参考的迁移未验证",
            "未观测横向形变",
        ],
    }
    summary["median_tangent_ratio"] = float(
        np.median([r["median_tangent_ratio"] for r in rows[:-1]])
    )
    summary["table_tangent_ratio"] = obs["median_tangent_ratio"]
    summary["transfer_reversal"] = any(
        r["extra_at_6N_mm"] > r["extra_mm"] for r in rows[:-1]
    )
    summary["empirical_only"] = (
        summary["transfer_reversal"]
        or fit["boundary"]
        or summary["repeat_test_mae_N"] < fit["test_mae_N"]
    )
    if summary["transfer_reversal"]:
        summary["issues"].append("扣除桌面后 6 至 8 N 表观压缩量反而减小")
    if any(r["clipped_stops"] for r in rows):
        summary["issues"].append("部分触觉达到量程，载荷取自腕力")
    if any(r["single_sample_stops"] for r in rows):
        summary["issues"].append("部分短停留仅 1 帧，停留点结果只供对照")
    if fit["boundary"]:
        summary["issues"].append("最优值处于搜索边界")
    if summary["repeat_test_mae_N"] < fit["test_mae_N"]:
        summary["issues"].append("未优于前几轮平均曲线")
    return {
        "name": name,
        **tr.meta,
        "summary": summary,
        "mesh": mesh,
        "reference": ref,
        "cycles": rows,
        "steps": tr.steps,
        "model": model,
        "sensitivity": sens,
        "grid_mm": GRID.tolist(),
        "motion_fit": fit,
        "without_reference": uncorrected,
        "stops_fit": stops,
        "repeat_force_N": baseline.tolist(),
    }, values


def render(out, report, media):
    results = report["results"]
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, ["episode", "name", *results[0]["summary"]], extrasaction="ignore"
        )
        writer.writeheader()
        for r in results:
            writer.writerow(
                {**r, **r["summary"], "issues": "、".join(r["summary"]["issues"])}
            )
    with (out / "curves.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "episode",
                "cycle",
                "role",
                "tip_from_2N_mm",
                "measured_N",
                "paired_FEM_N",
                "raw_FEM_N",
                "train_mean_N",
            ]
        )
        for r in results:
            for c in r["cycles"]:
                for vals in zip(
                    r["grid_mm"],
                    c["observed_N"],
                    r["motion_fit"]["force_N"],
                    r["without_reference"]["force_N"],
                    r["repeat_force_N"],
                ):
                    writer.writerow([r["episode"], c["cycle"], c["role"], *vals])
    with (out / "empirical_response.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "episode",
                "name",
                "tip_from_2N_mm",
                "mean_Fz_N",
                "min_Fz_N",
                "max_Fz_N",
                "training_cycles",
            ]
        )
        for r in results:
            z = np.array([c["observed_N"] for c in r["cycles"] if c["role"] == "fit"])
            writer.writerow([r["episode"], r["name"], 0, 2, 2, 2, len(z)])
            for vals in zip(r["grid_mm"], z.mean(0), z.min(0), z.max(0)):
                writer.writerow([r["episode"], r["name"], *vals, len(z)])
    data = json.dumps(
        {"report": report, "media": media},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    html = Path(__file__).with_name("press_pair.html").read_text()
    (out / "index.html").write_text(html.replace("/*DATA*/", data))
