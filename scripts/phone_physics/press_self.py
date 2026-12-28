"""Estimate the response of a finger and an object without external calibration.

Only training cycles determine the origin, evaluation grid, model and thresholds.
Each cycle is independently registered at the chosen preload.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import isotonic_regression
from scipy.spatial.transform import Rotation

from risk_mvp.real.tactile import FINGERS

from .assets import digest, geometry, positive
from .friction import indexed
from .friction_report import preview
from .friction_video import video
from .harness import reserve
from .press import CONFIG, capture, policy
from .press_fit import crossing
from .press_reference import lookup, orientations, speed, sustained
from .records import INBOX, RECORD, ROOT, item_name, read, resolve, write


def tare(tr, start):
    """Find a stable suffix near reversal, or use the verified initial zero."""
    base = np.asarray(tr.meta["wrist_zero_N"])
    ids = np.flatnonzero((tr.wt > start - 0.85) & (tr.wt < start - 0.025))
    for n in range(len(ids), 3, -1):
        idx = ids[-n:]
        if np.ptp(tr.arm[idx]) <= 0.25 and tr.w[idx, 2].std() <= 0.3:
            z = np.median(tr.w[idx], axis=0)
            if abs(z[2] - base[2]) > 0.6:
                raise ValueError("可能未卸载，不能置零")
            return z, float(tr.w[idx, 2].std()), float(tr.wt[idx[0]]), "local"
    if len(ids) < 4 or np.median(abs(tr.w[ids[-4:], 2] - base[2])) > 0.45:
        raise ValueError("缺少空载证据")
    return (
        base,
        float(tr.w[tr.wt < tr.first - 0.05, 2].std()),
        float(tr.wt[ids[-4]]),
        "initial",
    )


def other_contact(t, on, z, baseline, j):
    """Flag new pressure rather than persistent residuals on idle digits."""
    changed = on & (z >= baseline + 0.25)
    return sustained(t, np.delete(changed, j, axis=1).any(1))


def target_contact(t, on, z, baseline):
    """A stale signal can clear during loading. Require a fresh sustained rise."""
    active = on & (z >= baseline + 0.2)
    if baseline > 0:
        reset = sustained(t, z <= 0.05)
        if reset is not None:
            active |= (t >= reset + 0.08) & on & (z >= 0.2)
    return sustained(t, active)


def loading_suffix(x, tolerance=1.5):
    """Discard pre-positioning before the last major return, not small hand jitter."""
    x = np.asarray(x)
    turns = np.flatnonzero(x - np.minimum.accumulate(x[::-1])[::-1] > tolerance)
    if not len(turns):
        return 0
    j = int(turns[-1])
    return j + int(np.argmin(x[j:]))


def extract(tr, j, k, start, *, visual_confirmation=False, fit_after_s=None):
    zero, noise, free_start, source = tare(tr, start)
    window = tr.meta["loading_windows"][k - 1]
    steps = [s for s in tr.steps if s["cycle"] == k and s["phase"] == "load"]
    if window["end"] is None:
        raise ValueError("无完成的下压")
    end = next(
        (s["time_s"] for s in steps if s["wrist_N"][2] - zero[2] >= 8.0), window["end"]
    )
    # A video-reviewed placement may interrupt loading. Keep the *original*
    # unloaded tare and posture, but do not pool the placement with the press.
    free_end = start
    if fit_after_s is not None:
        if not start <= fit_after_s < end:
            raise ValueError("复核起点超出按压轮")
        start = fit_after_s
    hf = (tr.t >= start) & (tr.t <= end)
    free = (tr.t >= free_start) & (tr.t < free_end)
    if not hf.any() or not free.any():
        raise ValueError("缺少触觉帧")
    baseline = np.median(tr.force[free, :, 2], axis=0)
    z = tr.force[hf, :, 2]
    on = ((tr.raw[hf, :, :, 2] > 0).sum(2) >= 3) & (z >= 0.2)
    cut = other_contact(tr.t[hf], on, z, baseline, j)
    if cut is not None:
        end = min(end, cut - 0.04)
    before = tr.t[hf] <= end
    contact = target_contact(tr.t[hf][before], on[before, j], z[before, j], baseline[j])
    if contact is None and not (visual_confirmation and cut is None):
        raise ValueError("未确认独立目标指接触")
    keep = (tr.wt >= start) & (tr.wt <= end)
    if keep.sum() < 6 or np.diff(tr.wt[keep]).max() > 0.18:
        raise ValueError("加载采样不足或有断档")
    dx = tr.tips[keep, 0]
    load = tr.w[keep, 2] - zero[2]
    if contact is None and (noise > 0.25 or np.count_nonzero(load > 1.0) < 6):
        raise ValueError("视频已复核，但腕力支持不足")
    # Fitting sorted samples across a backward stroke can collapse a complete
    # force interval into one displacement. Preserve raw telemetry for audit.
    start_fit = loading_suffix(dx)
    x, f = lookup(dx[start_fit:], median_filter(load[start_fit:], size=3))
    if len(x) < 4 or f[-1] - f[0] < max(0.5, 6 * noise):
        raise ValueError("有效信号弱或位移不足")
    rot = orientations(
        np.median(tr.q[(tr.wt >= free_start) & (tr.wt < free_end)], 0)[None], j
    )[0]
    return {
        "episode": tr.meta["episode"],
        "cycle": k,
        "start_s": start,
        "end_s": end,
        "zero_N": zero.tolist(),
        "zero_std_N": noise,
        "zero_source": source,
        "continuous": window["continuous"],
        "other_contact_s": cut,
        "tactile_rise_s": contact,
        "contact_source": "tactile"
        if contact is not None
        else "reviewed_video_and_wrist",
        "wrist_at_rise_N": None
        if contact is None
        else float(np.interp(contact, tr.wt[keep], median_filter(load, size=3))),
        "tactile_baseline_N": baseline.tolist(),
        "rotation": rot.tolist(),
        "xy": np.c_[x, f].tolist(),
        "clipped_stops": sum(s["clipped"] for s in steps if s["time_s"] <= end),
        "fit_start_s": float(tr.wt[keep][start_fit]),
        "raw": np.c_[tr.wt[keep], dx, load].tolist(),
    }


def register(cycle, preload):
    x, f = np.asarray(cycle["xy"]).T
    a = crossing(f, x, preload)[0]
    return x - a, f, float(a)


def learn(train, *, preload_N=None):
    """Adapt to small/large travel and weak loads using fit cycles alone."""
    peak = min(8.0, min(c["xy"][-1][1] for c in train))
    preload = min(2.0, peak * 0.25)
    noise = max(c["zero_std_N"] for c in train)
    preload = max(preload, 0.15, 3 * noise)
    # After a long repositioning the retained branch may already be loaded.
    preload = max(preload, max(c["xy"][0][1] + c["zero_std_N"] for c in train))
    if preload_N is not None:
        # A short low-load stroke can still inform the empirical curve. Keep
        # the noise check and require an observed rise above the preload.
        if preload_N < preload or peak - preload_N < max(0.3, 2 * noise):
            raise ValueError("指定预载与实测信噪比不符")
        preload = preload_N
    elif peak < 0.6 or preload > peak * 0.5:
        raise ValueError("可用载荷相对零点波动太小")
    branches = [register(c, preload) for c in train]
    span = min(float(crossing(y, x, peak)[0]) for x, y, _ in branches)
    if span <= 0 or any(
        np.count_nonzero((x >= 0) & (x <= span)) < 3 for x, _, _ in branches
    ):
        raise ValueError("重叠行程不足以拟合")
    grid = np.linspace(0.0, span, 31)
    forces = np.array([np.interp(grid, x, y) for x, y, _ in branches])
    mean = forces.mean(0)
    slope = float(grid @ (mean - preload) / (grid @ grid))
    return {
        "preload_N": preload,
        "peak_N": peak,
        "grid_mm": grid.tolist(),
        "mean_N": mean.tolist(),
        "min_N": forces.min(0).tolist(),
        "max_N": forces.max(0).tolist(),
        "linear_N": (preload + grid * slope).tolist(),
        "noise_N": noise,
        "spread_N": float(np.abs(forces[:, 1:] - mean[1:]).mean()),
        "secant_N_mm": float((mean[-1] - preload) / span),
    }


def profile(model, response):
    """Check compatibility when a passive, unknown series displacement is allowed.

    Project residual travel on the cone of monotone functions of force. A flat
    force segment may span a travel interval. Penalize model mismatch in N on
    the same grid. No fit or threshold below uses a validation observation.
    """
    x = np.asarray(response["grid_mm"])
    f = np.asarray(response["mean_N"])
    d, unit = np.vstack(([0.0, 0.0], np.array(model["curve"])[:, :2])).T
    tol = max(response["noise_N"], response["spread_N"])
    records = []
    rigid = []
    for e in np.geomspace(0.01, 2.0, 401):
        load = e * unit
        if load[-1] < f[0]:
            continue
        base = np.interp(f[0], load, d)
        if base + x[-1] <= d[-1]:
            pred = np.interp(x + base, d, load)
            rigid.append(
                (float(abs(pred - f)[1:].mean()), float(e * 1e6), pred.tolist())
            )
        if load[-1] < f[-1]:
            continue
        obj = np.interp(f, load, d) - base
        extra = np.maximum(0.0, isotonic_regression(x - obj).x)
        pred_x = extra + obj
        # The isotonic projection pools the last point upward, preserving support.
        if pred_x[0] > 1e-8 or pred_x[-1] + 1e-8 < x[-1]:
            raise ValueError("等效行程范围异常")
        pred = np.interp(x, pred_x, f)
        mae = float(abs(f - pred)[1:].mean())
        records.append([float(e * 1e6), mae, float(obj[-1]), float(extra[-1])])
    compatible = [v[0] for v in records if v[1] <= tol]
    result = {
        "nu_assumed": model["nu"],
        "tolerance_N": tol,
        "profile_Pa_N_mm_mm": records,
        "search_Pa": [10000.0, 2000000.0],
        "compatible_envelope_Pa": (
            [min(compatible), max(compatible)] if compatible else None
        ),
        "reaches_upper_limit": bool(compatible and compatible[-1] == 2000000.0),
        "rigid_tip_proxy_Pa": None,
    }
    if rigid and min(rigid)[1] not in (rigid[0][1], rigid[-1][1]):
        _, proxy, force = min(rigid)
        result.update(rigid_tip_proxy_Pa=proxy, rigid_tip_N=force)
    return result


def score(response, cycle):
    if response["preload_N"] + 1e-9 < 3 * cycle["zero_std_N"]:
        raise ValueError("预载未超过留出空载噪声的三倍")
    x, y, a = register(cycle, response["preload_N"])
    grid = np.array(response["grid_mm"])
    mask = (grid > 0) & (grid <= x[-1])
    if mask.sum() < 3:
        raise ValueError("留出轮与训练行程重叠不足")
    actual = np.interp(grid[mask], x, y)
    errors = {
        key: float(abs(actual - np.array(response[key])[mask]).mean())
        for key in ("mean_N", "linear_N", "rigid_tip_N")
        if key in response
    }
    return {
        "origin_mm": a,
        "grid_coverage": float(mask.sum() / (len(grid) - 1)),
        "measured_N": [response["preload_N"], *actual.tolist()],
        "mae_N": errors,
    }


def fit_group(cycles, *, preload_N=None):
    """Reserve the last *scheduled* loading even when unusable. No silent re-split."""
    for i, c in enumerate(cycles):
        c["role"] = "test" if len(cycles) > 1 and i == len(cycles) - 1 else "fit"
    train = [c for c in cycles if c["role"] == "fit" and "excluded" not in c]
    if not train:
        raise ValueError("没有可拟合的按压轮")
    base = np.array(train[0]["rotation"])
    for c in cycles:
        if "excluded" in c:
            continue
        gap = float(
            np.degrees(
                Rotation.from_matrix(np.array(c["rotation"]) @ base.T).magnitude()
            )
        )
        c["angle_deg"] = gap
        if gap > 5.0:
            c["excluded"] = "起始指姿差超过 5°"
    train = [c for c in train if "excluded" not in c]
    return learn(train, preload_N=preload_N), len(train)


def asset(result, hashes):
    """Asset is optional. No object metadata or FEM is needed to export the curve."""
    name = result["name"]
    summary = result["summary"]
    path = INBOX / name / "object.json"
    meta = {}
    if path.is_file():
        meta = read(path)
        hashes[str(path.relative_to(ROOT))] = digest(path)
    if meta.get("mass_g") is not None:
        summary["mass_g"] = positive(meta["mass_g"], "mass_g")
    mesh, m = geometry(name)
    result["mesh"] = mesh
    if summary.get("mass_g"):
        summary["density_kg_m3"] = summary["mass_g"] / 1000 / mesh["volume_m3"]
    if result.get("plane_reference"):
        return  # The calibrated model builds its own fit and simulation mesh.
    if summary["body"] != "soft" or mesh["thin_shell"]:
        if "shell" not in result.get("setup", {}):
            result["issues"].append("按刚体或薄壳处理，仅输出按压响应")
        return
    from .press_fem import template
    from .press_shape import prepare

    setup = result.get("setup", {})
    m = prepare(m, setup)
    if "core_sigma_mm" in setup:
        result["core_volume_fraction"] = float(m.volume / mesh["volume_m3"])
        result["issues"].append("按压使用平滑实体，薄包装的独立刚度未辨识")
    # Restrict the solver to the local contact range. Never extrapolate it over deep strokes.
    cap = min(2 * result["radius_mm"], 0.6 * float(m.extents[2]) * 1000)
    model = template(
        m,
        result["nu_assumed"],
        result["radius_mm"],
        offset_mm=setup.get("offset_mm", [0.0, 0.0]),
        depths=np.r_[0.25, np.arange(0.5, cap + 0.001, 0.5)],
    )
    sensitivity = profile(model, result["response"])
    if "rigid_tip_N" in sensitivity:
        result["response"]["rigid_tip_N"] = sensitivity["rigid_tip_N"]
    summary["rigid_tip_proxy_Pa"] = sensitivity["rigid_tip_proxy_Pa"]
    for key in ("compatible_envelope_Pa", "reaches_upper_limit"):
        summary[key] = sensitivity[key]
    result.update(model=model, profile=sensitivity)


def analyze(group, hashes):
    result = {**group, "issues": []}
    cycles = result["cycles"]
    response, n = fit_group(cycles, preload_N=group.get("setup", {}).get("load_min_N"))
    rule = policy(group["name"])
    summary = {
        **rule,
        "train_cycles": n,
        "secant_N_mm": response["secant_N_mm"],
        "E_Pa": None,
        "nu": None,
        "mass_g": None,
        "density_kg_m3": None,
        "rigid_tip_proxy_Pa": None,
        "nu_assumed": group["nu_assumed"] if rule["body"] == "soft" else None,
        "compatible_envelope_Pa": None,
        "reaches_upper_limit": None,
        "test_mae_N": None,
        "linear_test_mae_N": None,
        "rigid_tip_test_mae_N": None,
        "coverage": None,
    }
    result.update(summary=summary, response=response)
    if response["peak_N"] < 1.0:
        result["issues"].append("低载荷，共同行程曲线仅作诊断。模量另按完整覆盖指定载荷窗的轮次拟合")
    if any(c.get("continuous") for c in cycles) and not all(
        c.get("continuous") for c in cycles
    ):
        result["issues"].append("包含连续和分步下压，滚动、速度和松弛可能影响响应")
    try:
        asset(result, hashes)
    except (
        ValueError,
        RuntimeError,
        ImportError,
        OSError,
        np.linalg.LinAlgError,
    ) as err:
        result["issues"].append("资产或有限元不可用，保留实测曲线。" + str(err))
    for c in cycles:
        if "excluded" in c:
            result["issues"].append(
                f"记录 {c['episode']} 第 {c['cycle']} 轮排除，{c['excluded']}"
            )
            continue
        try:
            if "fit_start_s" in c and c["fit_start_s"] > c["start_s"] + 0.2:
                result["issues"].append(
                    f"第 {c['cycle']} 轮中途回撤，仅使用 {c['fit_start_s']:.2f} 秒后的加载段"
                )
            c.update(score(response, c))
        except ValueError as err:
            if c["role"] == "fit":
                raise
            c["excluded"] = str(err)
            result["issues"].append(f"留出轮不可评分，{err}")
            continue
        if c["role"] == "test":
            summary.update(
                test_mae_N=c["mae_N"]["mean_N"],
                linear_test_mae_N=c["mae_N"]["linear_N"],
                rigid_tip_test_mae_N=c["mae_N"].get("rigid_tip_N"),
                coverage=c["grid_coverage"],
            )
    if summary["test_mae_N"] is None:
        result["issues"].append("无有效留出轮，未验证")
    elif summary["coverage"] < 0.999:
        result["issues"].append("只在留出轮实测覆盖区间评分")
    if any(c.get("other_contact_s") is not None for c in cycles):
        result["issues"].append("检测到其他指新增载荷，已截断")
    for c in cycles:
        if c.get("contact_source") == "reviewed_video_and_wrist":
            result["issues"].append(
                f"记录 {c['episode']} 第 {c['cycle']} 轮触觉残留，单指接触由视频复核，仅按腕力与关节行程拟合"
            )
        elif c.get("wrist_at_rise_N", 0) > 1.0:
            result["issues"].append(
                f"记录 {c['episode']} 第 {c['cycle']} 轮目标指确认新增触觉时腕力已达 "
                f"{c['wrist_at_rise_N']:.2f} N，前段仅由腕力与关节行程支持"
            )
    if any(c.get("zero_source") == "initial" for c in cycles):
        result["issues"].append("快速换向时复用初始腕力零点")
    if any(c.get("clipped_stops") for c in cycles):
        result["issues"].append("部分触觉达到量程，载荷取自腕力")
    return result


def collect(root, info, sizes, cfg, report, episode, groups, media):
    for row in sorted(cfg["episodes"], key=lambda a: a["episode"]):
        k = row["episode"]
        if episode is not None and k != episode:
            continue
        name = resolve(row["name"])
        policy(name)
        print(f"[{k}/{len(sizes)}] {name} 读取本物体按压记录", flush=True)
        if len(row["fingers"]) != 1:
            raise ValueError("物体独立模式限单指，原多指模式请使用 single_press")
        tr = capture(root, cfg, row, info, sizes[k])
        j = FINGERS.index(row["fingers"][0])
        rate = speed(tr.moves)
        if rate is None:
            raise ValueError("同条记录下压速度混合，请检查动作日志")
        steps = tuple(
            sorted(
                {float(m["step_mm"]) for m in tr.moves if m["event"] in ("e", "hold_e")}
            )
        )
        key = (name, j, rate, steps)
        group = groups.setdefault(
            key,
            {
                "name": name,
                "finger": FINGERS[j],
                "rate_mm_s": rate,
                "steps_mm": list(steps),
                "setup": row.get("setup", {}),
                **(
                    {"plane_reference": cfg["plane_reference"]}
                    if cfg.get("plane_reference")
                    else {}
                ),
                "nu_range": row.get("nu_range"),
                "nu_assumed": row.get("nu_assumed", 0.4),
                "radius_mm": float(tr.radii[0] * 1000),
                "cycles": [],
            },
        )
        if group["setup"] != row.get("setup", {}) or group["nu_range"] != row.get(
            "nu_range"
        ):
            raise ValueError("不能合并摆放或材料假设不同的记录")
        if group["nu_assumed"] != row.get("nu_assumed", 0.4):
            raise ValueError("同物体同条件的 ν 假设不一致")
        report["inputs"].append({**tr.meta, "dataset": cfg["dataset"]})
        if row.get("permanent_set_suspected"):
            group["permanent_set_suspected"] = True
        reviewed = row.get("reviewed_single_finger_cycles", [])
        if any(
            type(i) is not int or not 1 <= i <= len(tr.meta["cycle_starts_s"])
            for i in reviewed
        ):
            raise ValueError("视频复核轮次超出范围")
        good = []
        for i, start in enumerate(tr.meta["cycle_starts_s"], 1):
            try:
                c = extract(
                    tr,
                    j,
                    i,
                    start,
                    visual_confirmation=i in reviewed,
                    fit_after_s=row.get("fit_after_s", {}).get(str(i)),
                )
                if cfg.get("plane_reference"):
                    from .press_calibrated import recovery

                    c["recovery"] = recovery(tr, c, i)
                good.append(c)
            except ValueError as err:
                c = {"episode": k, "cycle": i, "excluded": str(err)}
            c["dataset"] = cfg["dataset"]
            group["cycles"].append(c)
        if good:
            roi = {"press": {"finger_box": cfg["roi"], "object_box": cfg["roi"]}}
            frames, _ = video(tr.clip, roi, cfg["size"], sizes[k], preview_width=360)
            for c in good:
                ids = np.flatnonzero((tr.wt >= c["start_s"]) & (tr.wt <= c["end_s"]))
                tag = f"{cfg['dataset']}-{k}-{c['cycle']}"
                c["media"] = tag
                media[tag] = preview(c, frames[ids], None, tr.ft[ids], {}, {})
            del frames
        del tr


def run(root, info, sizes, cfg, report, episode, join=None, profile_path=None):
    from .press_shared import apply

    reference = cfg.get("plane_reference")
    if reference and (profile_path or join):
        raise ValueError("硬平面标定模式请按单批次运行，不叠加跨物体参考")
    groups = {}
    media = {}
    report.update(
        inputs=[], rejected=[], mode="object_press", datasets=[cfg["dataset"]]
    )
    collect(root, info, sizes, cfg, report, episode, groups, media)
    for ds in join or []:
        ds = item_name(ds)
        if ds in report["datasets"]:
            raise ValueError("不可重复合并数据集")
        path = CONFIG / (ds + ".json")
        d = RECORD / "press" / ds
        conf = read(path)
        meta, counts = indexed(d, "press")
        if (
            conf.get("mode") != "object_press"
            or conf["dataset"] != ds
            or sorted(r["episode"] for r in conf["episodes"]) != sorted(counts)
        ):
            raise ValueError("合并数据集的标注或编号错误")
        for f in (
            path,
            d / "experiment.json",
            d / "meta/info.json",
            d / "meta/episodes.jsonl",
        ):
            report["hashes"][str(f.relative_to(ROOT))] = digest(f)
        report["datasets"].append(ds)
        report.setdefault("joined_settings", []).append(conf)
        collect(d, meta, counts, conf, report, None, groups, media)
    for group in groups.values():
        try:
            r = analyze(group, report["hashes"])
        except ValueError as err:
            report["rejected"].append({**group, "reason": str(err)})
            print(f"{group['name']} 跳过，{err}")
            continue
        report["results"].append(r)
        s = r["summary"]
        status = (
            "无有效留出轮"
            if s["test_mae_N"] is None
            else f"留出 MAE {s['test_mae_N']:.3f} N"
        )
        print(f"{r['name']}  {s['train_cycles']} 轮拟合，{status}，未写入资产")
    if not report["results"]:
        raise ValueError(
            "无可用物体。"
            + str(
                [
                    (g["name"], [c.get("excluded", g["reason"]) for c in g["cycles"]])
                    for g in report["rejected"]
                ]
            )
        )
    if profile_path:
        report["reference_sha256"] = digest(profile_path)
    artifacts = {}
    if reference:
        from .press_calibrated import calibrate

        artifacts = calibrate(report, reference)
    else:
        apply(report, read(profile_path) if profile_path else None)
    for r in report["results"]:
        if "indentation" in r:
            s = r["summary"]
            print(
                f"{r['name']}  {s['E_load_range_N'][0]:g}–{s['E_load_range_N'][1]:g} N 条件 E {s['E_candidate_Pa'] / 1000:.2f} kPa，假设 ν {s['nu_assumed']}"
            )
    out = reserve(("press_joint_" if join else "press_") + cfg["dataset"])
    for name, (surface, tet) in artifacts.items():
        sub = out / name
        sub.mkdir()
        (sub / "press_proxy.ply").write_bytes(surface)
        np.savez_compressed(sub / "candidate_tets.npz", **tet)
    write(
        out / ("plane.json" if reference else "hand_profile.json"),
        report["shared_reference"],
    )
    write(
        out / "parameters.json",
        [
            {
                "name": r["name"],
                "finger": r["finger"],
                "rate_mm_s": r["rate_mm_s"],
                "steps_mm": r["steps_mm"],
                "preload_N": r["response"]["preload_N"],
                "span_mm": r["response"]["grid_mm"][-1],
                **r["summary"],
                "issues": r["issues"] + r.get("indentation", {}).get("flags", []),
            }
            for r in report["results"]
        ],
    )
    write(out / "estimates.json", report)
    write(
        out / "indentation.json",
        {
            "load_unit": "N",
            "travel_unit": "mm",
            "E_unit": "Pa",
            "results": [
                {
                    k: r[k]
                    for k in (
                        "name",
                        "finger",
                        "rate_mm_s",
                        "steps_mm",
                        "summary",
                        "indentation",
                    )
                }
                for r in report["results"]
                if "indentation" in r
            ],
        },
    )
    render(out, report, media)
    print((out / "index.html").as_uri())
    return out


def render(out, report, media):
    results = report["results"]
    keys = [
        "name",
        "finger",
        "rate_mm_s",
        "steps_mm",
        *dict.fromkeys(k for r in results for k in r["summary"]),
    ]
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, keys, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow({**r, **r["summary"]})
    with (out / "empirical_response.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "name",
                "finger",
                "rate_mm_s",
                "steps_mm",
                "tip_from_preload_mm",
                "preload_N",
                "mean_N",
                "min_N",
                "max_N",
                "linear_N",
                "rigid_tip_N",
            ]
        )
        for r in results:
            p = r["response"]
            for i, x in enumerate(p["grid_mm"]):
                writer.writerow(
                    [
                        r["name"],
                        r["finger"],
                        r["rate_mm_s"],
                        r["steps_mm"],
                        x,
                        p["preload_N"],
                        *[
                            p[key][i] if key in p else None
                            for key in (
                                "mean_N",
                                "min_N",
                                "max_N",
                                "linear_N",
                                "rigid_tip_N",
                            )
                        ],
                    ]
                )
    data = json.dumps(
        {"report": report, "media": media},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    html = Path(__file__).with_name("press_self.html").read_text()
    (out / "index.html").write_text(html.replace("/*DATA*/", data))
