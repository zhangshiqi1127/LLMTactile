"""Rigid plane reference for one finger. Never treat the residual as pad strain."""

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import isotonic_regression
from scipy.spatial.transform import Rotation

from risk_mvp.real.tactile import FINGERS

from .assets import digest
from .friction import indexed
from .grip_drive import geometry
from .motion import transforms
from .press_fit import crossing
from .records import RECORD, ROOT, item_name, read


def sustained(t, mask, seconds=0.08):
    """First uninterrupted interval. Gaps in telemetry break the run."""
    ix = np.flatnonzero(mask)
    if len(ix):
        cuts = np.flatnonzero((np.diff(ix) > 1) | (np.diff(t[ix]) > 0.1)) + 1
        for run in np.split(ix, cuts):
            if t[run[-1]] - t[run[0]] >= seconds:
                return float(t[run[0]])
    return None


def contact_bounds(tr, j):
    force = tr.force
    n = (tr.raw[:, :, :, 2] > 0).sum(2)
    others = np.arange(5) != j
    other = ((n[:, others] >= 3) & (force[:, others, 2] >= 0.5)).any(1)
    sat = (
        (np.abs(force[:, j, :2]) >= 12.7).any(1)
        | (force[:, j, 2] >= 25.5)
        | (tr.raw[:, j, :, 2] >= 255).any(1)
        | (np.abs(tr.raw[:, j, :, :2].astype(float)) >= 127).any((1, 2))
    )
    touch = sustained(tr.t, (n[:, j] >= 3) & (force[:, j, 2] >= 0.2))
    if touch is None:
        raise ValueError("未确认目标手指接触")
    cross = sustained(tr.t, other)
    first_other = float(tr.t[other][0]) if other.any() else None
    clipped = float(tr.t[sat][0]) if sat.any() else None
    approx = sustained(
        tr.wt,
        (tr.wt > tr.first) & (tr.w[:, 2] - tr.meta["wrist_zero_N"][2] > 0.6),
        0.25,
    )
    if approx is None:
        raise ValueError("没有持续腕部载荷")
    stop = min(touch, approx) - 0.5
    pre = (tr.wt >= stop - 3) & (tr.wt <= stop)
    if pre.sum() < 8 or np.std(tr.w[pre, 2]) > 0.4:
        raise ValueError("缺少稳定的近接触空载基线")
    baseline = np.median(tr.w[pre], 0)
    return {
        "touch_s": touch,
        "rise_s": approx,
        "other_first_s": first_other,
        "other_s": cross,
        "clip_s": clipped,
        "tare_s": [stop - 3, stop],
        "zero_N": baseline.tolist(),
        "zero_std_N": float(np.std(tr.w[pre, 2])),
    }


def orientations(q, j):
    parents, layout = geometry()
    return transforms(q, layout[j]["link_name"], parents)[0]


def speed(moves):
    v = sorted({float(m["speed_mm_s"]) for m in moves if m["event"] in ("e", "hold_e")})
    return v[0] if len(v) == 1 else None


def compare(ds, j, base_rotation, rate, hashes):
    """Read the actual starting configuration, not just the experiment label."""
    if not ds:
        return []
    root = RECORD / "press" / item_name(ds)
    config = ROOT / "configs/phone_physics/press" / (ds + ".json")
    cfg = read(config)
    info, sizes = indexed(root, "press")
    if cfg["dataset"] != ds or sorted(e["episode"] for e in cfg["episodes"]) != sorted(
        sizes
    ):
        raise ValueError("对照数据集标注错误")
    files = [
        config,
        root / "meta/info.json",
        root / "meta/episodes.jsonl",
        root / "experiment.json",
    ]
    out = []
    for row in cfg["episodes"]:
        i = row["episode"] - 1
        path = root / info["data_path"].format(
            episode_index=i, episode_chunk=i // info["chunks_size"]
        )
        log = root / "tactile_hf" / f"episode_{i:06d}.moves.jsonl"
        files.extend([path, log])
        moves = [
            json.loads(line) for line in log.read_text().splitlines() if line.strip()
        ]
        first = next(m["monotonic_ns"] for m in moves if m["event"] == "e")
        tab = pq.read_table(
            path, columns=["observation.state", "observation.arm_read_end_monotonic_ns"]
        )
        free = np.array(tab[1].to_pylist()).ravel() < first - 50_000_000
        names = info["features"]["observation.state"]["names"]
        cols = [
            names.index(f"{part}_joint_{k}.pos")
            for part, count in (("arm", 6), ("hand", 12))
            for k in range(count)
        ]
        if free.sum() < 6:
            raise ValueError("对照数据缺少初始姿态")
        pose = np.median(np.array(tab[0].to_pylist())[free][:, cols], 0)
        R = orientations(pose[None], j)[0]
        angle = float(np.degrees(Rotation.from_matrix(R @ base_rotation.T).magnitude()))
        reasons = []
        if row["fingers"] != [FINGERS[j]]:
            reasons.append("接触指配置不同")
        if angle > 5:
            reasons.append("初始姿态相差超过 5°")
        v = speed(moves)
        if rate is None or rate != v:
            reasons.append("速度不匹配")
        if row.get("surface") != "flat":
            reasons.append("接触面非平面")
        out.append(
            {
                "episode": i + 1,
                "name": row["name"],
                "fingers": row["fingers"],
                "orientation_gap_deg": angle,
                "speed_mm_s": v,
                "issues": reasons,
                "applied": False,
            }
        )
    hashes.update({str(p.relative_to(ROOT)): digest(p) for p in files})
    return out


def lookup(x, y):
    """Non-extrapolating, shape-constrained compliance using unique force knots."""
    knots, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    pooled = np.bincount(inverse, weights=y) / counts
    return knots, isotonic_regression(pooled, weights=counts).x


def response(steps, noise=0.0):
    """Model apparent travel vs. Fz; evaluate by withholding entire interior stops."""
    force = np.array([s["Fz_N"] for s in steps])
    displacement = np.array([[s["arm_mm"], s["tip_mm"]] for s in steps])
    if len(force) < 5 or force.min() > 2 or force.max() < 8:
        raise ValueError("稳定、未饱和的单指停留点不足，未覆盖 2 到 8 N")
    anchor, _ = crossing(force, displacement, 2.0)
    high, _ = crossing(force, displacement, 8.0)
    delta = high - anchor
    if np.any(delta <= 0):
        raise ValueError("下压位移反向，拒绝构建参考曲线")
    for s, pair in zip(steps, displacement - anchor):
        s["arm_from_2N_mm"], s["tip_from_2N_mm"] = pair.tolist()
    if np.any(np.diff(force) < -0.5):
        raise ValueError("加载时力显著下降，请核对是否松脱")
    x, y = lookup(force, displacement[:, 1])
    errors = []
    removed = []
    shifted = []
    for dz in [-noise, noise]:
        if force[0] + dz < 2 and force.max() + dz >= 8:
            shifted.append(
                float(
                    crossing(force + dz, displacement, 8.0)[0][1]
                    - crossing(force + dz, displacement, 2.0)[0][1]
                )
            )
    # Fit absolute travel inside each fold so the held-out point cannot affect the origin.
    for i, f in enumerate(force):
        idx = np.arange(len(force)) != i
        if force[idx][0] < 2 and force[idx].max() >= 8:
            p = displacement[idx, 1]
            removed.append(
                float(crossing(force[idx], p, 8.0)[0] - crossing(force[idx], p, 2.0)[0])
            )
        xx, yy = lookup(force[idx], displacement[idx, 1])
        if not xx[0] < f < xx[-1]:
            continue
        line = np.polyfit(force[idx], displacement[idx, 1], 1)
        errors.append(
            np.abs(
                np.array([np.polyval(line, f), np.interp(f, xx, yy)])
                - displacement[i, 1]
            )
        )
    if len(errors) < 2:
        raise ValueError("有效独立载荷点不足")
    e = np.array(errors)
    return {
        "n": len(force),
        "leave_one_travel_mm": removed,
        "shifted_travel_mm": shifted,
        "load_range_N": [float(x[0]), float(x[-1])],
        "arm_2_to_8_mm": float(delta[0]),
        "tip_2_to_8_mm": float(delta[1]),
        "arm_secant_N_mm": float(6 / delta[0]),
        "tip_secant_N_mm": float(6 / delta[1]),
        "table_N_mm": np.c_[x, y - np.interp(2.0, x, y)].tolist(),
        "loo_n": len(e),
        "linear_loo_mae_mm": float(e[:, 0].mean()),
        "lookup_loo_mae_mm": float(e[:, 1].mean()),
        "lookup_max_error_mm": float(e[:, 1].max()),
    }


def classify(step, limits, j):
    if step["phase"] != "load":
        return "release"
    if limits["other_s"] is not None and step["next_s"] >= limits["other_s"]:
        return "other"
    if limits["clip_s"] is not None and step["next_s"] >= limits["clip_s"]:
        return "clipped"
    if step["time_s"] < limits["rise_s"] or step["Fz_N"] < 0.5:
        return "free"
    if (
        step["time_s"] < limits["touch_s"]
        or step["taxels"][j] < 3
        or step["tactile_z_N"][j] < 0.2
    ):
        return "unconfirmed"
    if any(v >= 3 for k, v in enumerate(step["taxels"]) if k != j):
        return "other"
    return "used"


def evaluate(tr, cfg, row, hashes):
    if len(row["fingers"]) != 1:
        raise ValueError("硬平面参考只支持一根指定手指")
    j = FINGERS.index(row["fingers"][0])
    bounds = contact_bounds(tr, j)
    w = tr.w - np.asarray(bounds["zero_N"])
    for s in tr.steps:
        load = np.array(s["wrist_N"]) - bounds["zero_N"]
        s.update(
            Fz_N=float(load[2]),
            horizontal_N=float(np.linalg.norm(load[:2])),
            sdk_z_N=s["tactile_z_N"][j],
            active=s["taxels"][j],
        )
        s["status"] = classify(s, bounds, j)
    valid = [s for s in tr.steps if s["status"] == "used"]
    stats = response(valid, bounds["zero_std_N"])
    free_pose = np.median(tr.q[tr.wt < tr.first - 0.05], 0)
    rate = speed(tr.moves)
    transfer = compare(
        cfg.get("compare"), j, orientations(free_pose[None], j)[0], rate, hashes
    )
    halt = tr.moves[-1] if tr.moves[-1]["event"] == "halt" else None
    issues = ["单轮加载，未独立验证"]
    if not any(s["phase"] == "release" for s in tr.steps):
        issues.append("无回退观测")
    if bounds["clip_s"] is not None:
        issues.append("触觉达到量程边界")
    if bounds["other_s"] is not None:
        issues.append("其他手指有读数")
    if halt:
        issues.append("末步 halt，已排除")
    stats.update(
        **bounds,
        issues=issues,
        rate_mm_s=rate,
        halt=halt,
        halt_norm_N=float(np.linalg.norm(halt["force_N"])) if halt else None,
        median_horizontal_fraction=float(
            np.median([s["horizontal_N"] / s["Fz_N"] for s in valid])
        ),
        pad_only_compliance_mm_N=None,
        automatic_transfer=False,
    )
    rec = {
        "name": row["name"],
        **tr.meta,
        "initial_q": free_pose.tolist(),
        "summary": stats,
        "steps": tr.steps,
        "transfer": transfer,
    }
    f = tr.force[np.searchsorted(tr.t, tr.ft)]
    values = np.c_[
        w[:, 2],
        tr.arm,
        tr.tips[:, 0],
        f[:, j, 2],
        np.max(np.delete(f[:, :, 2], j, axis=1), axis=1),
    ]
    return rec, values


def render(out, report, media):
    columns = [
        "episode",
        "name",
        "finger",
        "n",
        "rate_mm_s",
        "arm_2_to_8_mm",
        "tip_2_to_8_mm",
        "tip_secant_N_mm",
        "lookup_loo_mae_mm",
        "linear_loo_mae_mm",
        "clip_s",
        "other_first_s",
        "other_s",
        "halt_norm_N",
        "automatic_transfer",
    ]
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        for r in report["results"]:
            writer.writerow({**r, **r["summary"], "finger": r["fingers"][0]})
    with (out / "reference.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "episode",
                "finger",
                "wrist_Fz_N",
                "apparent_tip_mm_from_2N",
                "diagnostic_only",
            ]
        )
        for r in report["results"]:
            for load, travel in r["summary"]["table_N_mm"]:
                writer.writerow([r["episode"], r["fingers"][0], load, travel, True])
    with (out / "steps.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            [
                "episode",
                "time_s",
                "frame",
                "status",
                "samples",
                "Fz_N",
                "horizontal_N",
                "sdk_z_N",
                "active",
                "arm_mm",
                "tip_mm",
                "arm_from_2N_mm",
                "tip_from_2N_mm",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        for r in report["results"]:
            for s in r["steps"]:
                writer.writerow({"episode": r["episode"], **s})
    payload = json.dumps(
        {"report": report, "media": media},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    html = Path(__file__).with_name("press_reference.html").read_text()
    (out / "index.html").write_text(html.replace("/*DATA*/", payload))
