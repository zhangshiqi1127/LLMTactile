"""按硬平面参考拟合局部压入。仅使用前几轮，末轮留给固定参数的行程检验。"""

from io import BytesIO
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import median_filter

from risk_mvp.real.tactile import FINGERS

from .assets import digest, geometry
from .elastic import proxy
from .friction import indexed
from .press import CONFIG, capture
from .press_fem import template
from .press_fit import crossing
from .press_reference import speed
from .press_shape import transform
from .press_shared import same_protocol, test_mae
from .records import RECORD, ROOT, item_name, read


def recovery(tr, c, i):
    """记录卸载时的同力行程差。不能从迟滞推断永久变形或断裂。"""
    windows = tr.meta["loading_windows"]
    end = windows[i - 1]["end"]
    stop = windows[i]["start"] if i < len(windows) else tr.wt[-1]
    mask = (tr.wt >= end) & (tr.wt < stop)
    x, f = np.asarray(c["xy"]).T
    if mask.sum() < 4 or f[0] >= 1 or f[-1] < 1:
        return None
    load = median_filter(tr.w[mask, 2] - c["zero_N"][2], size=3)
    tip = tr.tips[mask, 0]
    at = np.flatnonzero((load[:-1] > 1) & (load[1:] <= 1))
    gap = None
    if len(at):
        j = at[0]
        if tr.wt[mask][j + 1] - tr.wt[mask][j] < 0.18:
            y = np.interp(1.0, load[j : j + 2][::-1], tip[j : j + 2][::-1])
            gap = float(y - crossing(f, x, 1.0)[0])
    return {"unload_minus_load_1N_mm": gap, "end_median_N": float(np.median(load[-4:]))}


def reference(ds):
    from .press_self import extract

    ds = item_name(ds)
    path = CONFIG / (ds + ".json")
    cfg = read(path)
    root = RECORD / "press" / ds
    info, sizes = indexed(root, "press")
    if (
        cfg["mode"] != "rigid_reference"
        or cfg["dataset"] != ds
        or len(sizes) != 1
        or len(cfg["episodes"]) != 1
    ):
        raise ValueError("需要单条硬平面参考")
    row = cfg["episodes"][0]
    (finger,) = row["fingers"]
    tr = capture(root, cfg, row, info, sizes[1])
    (start,) = tr.meta["cycle_starts_s"]
    c = extract(tr, FINGERS.index(finger), 1, start)
    return {
        "dataset": ds,
        "finger": finger,
        "rate_mm_s": speed(tr.moves),
        "steps_mm": sorted(
            {float(m["step_mm"]) for m in tr.moves if m["event"] in ("e", "hold_e")}
        ),
        "rotation": c["rotation"],
        "zero_std_N": c["zero_std_N"],
        "xy": c["xy"],
        "sha256": tr.meta["sha256"],
        "config_sha256": digest(path),
    }


def travel(c, loads):
    x, f = np.asarray(c["xy"]).T
    if (
        3 * c["zero_std_N"] >= loads[0]
        or np.any(np.diff(x) <= 0)
        or np.any(np.diff(f) < 0)
        or not np.isfinite([x, f]).all()
    ):
        raise ValueError("零点噪声过大或曲线无效")
    d = np.array([crossing(f, x, a)[0] for a in loads])
    if np.count_nonzero((x >= d[0]) & (x <= d[-1])) < 3:
        raise ValueError("载荷窗内位移采样不足")
    return d - d[0], float(d[0])


def paired_shell(mesh, setup):
    """外壁和折返的内壁共用对角线，避免薄壁在变径处交叉。"""
    n, step = setup["ring_samples"], setup["ring_stride"]
    rows = np.asarray(setup["outer_rows"], dtype=int)
    count, rem = divmod(len(mesh.vertices) - 2, n)
    if (rem or step < 1 or n % step or n // step < 12 or rows.size < 3
            or rows[0] < 0 or rows[-1] >= count // 2 or np.any(np.diff(rows) <= 0)):
        raise ValueError("内外壁配对采样无效")
    col = (np.arange(0, n, step) + setup.get("ring_phase", 0)) % n
    rings = np.r_[rows, count - 1 - rows[::-1]]
    ids = (rings[:, None] * n + col).ravel()
    k, p = len(col), len(ids)
    i = np.arange(p - k)
    j = i + 1 - k * ((i + 1) % k == 0)
    inner = i >= k * len(rows)
    t1, t2 = np.c_[i, j, j + k], np.c_[i, j + k, i + k]
    t1[inner] = np.c_[i, j, i + k][inner]
    t2[inner] = np.c_[j, j + k, i + k][inner]
    a = np.arange(k)
    b = (a + 1) % k
    faces = np.vstack((t1, t2, np.c_[a * 0 + p, b, a],
                       np.c_[a * 0 + p + 1, a + p - k, b + p - k]))
    return trimesh.Trimesh(mesh.vertices[np.r_[ids, -2, -1]], faces, process=False)


def simulation_mesh(mesh, setup):
    """保持米制和局部坐标。规则薄壁保留两侧曲面，疏松多层才显式取包络。"""
    if "outer_rows" in setup:
        m = paired_shell(mesh, setup)
    elif "ring_stride" in setup:
        step, n = setup["ring_stride"], setup["ring_samples"]
        v = mesh.vertices
        if step < 1 or n % step or (len(v) - 2) % n:
            raise ValueError("环采样数与网格不匹配")
        idx = np.r_[np.arange(0, len(v) - 2, step), len(v) - 2, len(v) - 1]
        mapping = np.r_[np.arange(len(v) - 2) // step, len(idx) - 2, len(idx) - 1]
        g = mapping[mesh.faces]
        faces = g[(np.diff(np.sort(g, axis=1), axis=1) > 0).all(1)]
        m = trimesh.Trimesh(v[idx], faces, process=False)
    else:
        target = mesh.convex_hull if setup.get("porous_envelope") else mesh
        m = proxy(target)[0]
    if (
        not m.is_volume
        or m.body_count != 1
        or np.max(abs(m.extents / mesh.extents - 1)) > 0.055
        or (not setup.get("porous_envelope") and abs(m.volume / mesh.volume - 1) > 0.04)
    ):
        raise ValueError("力学代理网格尺寸或体积异常")
    return m


def estimate(curve, loads, train, hand):
    """Profiling out a cycle-specific origin avoids over-weighting the first crossing."""
    d, f = np.vstack(([0.0, 0.0], np.asarray(curve)[:, :2])).T
    if np.any(np.diff(f) <= 0) or np.any(np.diff(d) <= 0):
        raise ValueError("压入响应不单调")
    grid = np.geomspace(
        0.0005, 500.0, 2401
    )  # MPa, includes soft foams and structural shells
    grid = grid[grid * f[-1] >= loads[-1]]
    if len(grid) < 3:
        raise ValueError("候选没有覆盖载荷区间")
    depth = np.interp(loads / grid[:, None], f, d)
    pred = depth - depth[:, 0, None] + hand
    residual = pred[:, None, :] - train[None, :, :]
    residual -= residual.mean(axis=2, keepdims=True)
    # Soft-L1, fixed scale in mm; equal weight per repeat, no validation input.
    loss = (np.hypot(residual, 0.25) - 0.25).mean(axis=(1, 2))
    k = int(np.argmin(loss))
    return {
        "E_Pa": float(grid[k] * 1e6),
        "predicted_mm": pred[k].tolist(),
        "at_limit": k in (0, len(grid) - 1),
        "depths_mm": depth[k, [0, -1]].tolist(),
        "fit_mae_mm": float(abs(pred[k, 1:] - train[:, 1:]).mean()),
    }


def load_window(setup, table):
    """低载下用已接触段的割线柔顺性，避免将空程漂移视为指腹形变。"""
    low, high = setup.get("load_min_N", 1.0), setup.get("load_max_N", 4.0)
    if low == 1.0 and 1.5 <= high <= 4.0:
        loads = np.linspace(1.0, high, 1 + round(4 * (high - 1)))
        return loads, travel(table, loads)[0]
    if not (0.4 <= low < 1.0 and low + 0.5 <= high <= 3.0):
        raise ValueError("按压载荷窗无效")
    dx, _ = travel(table, np.linspace(1.0, 3.0, 9))
    loads = np.linspace(low, high, 1 + round(8 * (high - low)))
    return loads, (loads - low) * (dx[-1] / 2)


def identify(r, table):
    if not same_protocol(r, table):
        raise ValueError("硬平面参考与手指、速度、步长或姿态不匹配")
    setup = r["setup"]
    loads, hand = load_window(setup, table)
    measurements = []
    for c in r["cycles"]:
        if "excluded" in c:
            continue
        try:
            dx, origin = travel(c, loads)
        except ValueError as exc:
            r["issues"].append(f"第 {c['cycle']} 轮未用于 E 估计，{exc}")
            continue
        measurements.append(
            {
                "cycle": c["cycle"],
                "role": c["role"],
                ("at_1N_mm" if loads[0] == 1 else "at_preload_mm"): origin,
                "relative_mm": dx.tolist(),
                "recovery": c["recovery"],
            }
        )
    train = np.array([v["relative_mm"] for v in measurements if v["role"] == "fit"])
    if not len(train):
        raise ValueError("缺少有效拟合轮")
    test = next(
        (np.array(v["relative_mm"]) for v in measurements if v["role"] == "test"), None
    )
    meta, mesh = geometry(r["name"])
    if meta["sha256"] != r["mesh"]["sha256"]:
        raise ValueError("按压期间网格发生变化")
    surface = simulation_mesh(mesh, setup).export(file_type="ply")
    m = trimesh.load(BytesIO(surface), file_type="ply", process=False)
    volume = float(m.volume)
    pose = transform(setup)
    m.apply_transform(pose)
    porous = setup.get("porous_envelope", False)
    cap = setup.get("depth_limit_mm", 34 if porous else 12)
    if not 1 <= cap <= 34:
        raise ValueError("压入深度上限无效")
    depths = np.r_[
        0.15,
        0.3,
        0.5,
        0.75,
        np.arange(1.0, min(cap, 600 * m.extents[2]) + 0.01, 0.5),
    ]
    nu = r["nu_assumed"]
    lo, hi = r["nu_range"]
    if not (0 < lo < nu < hi < 0.5 and np.isclose(nu, (lo + hi) / 2)):
        raise ValueError("请给出有效的泊松比假设区间与中点")

    offset = np.asarray(setup.get("offset_mm", [0.0, 0.0]), dtype=float)

    def solve(value, out=None, position=offset):
        return template(
            m,
            value,
            r["radius_mm"],
            offset_mm=position.tolist(),
            depths=depths,
            corotated=not porous,
            valid_prefix=True,
            prepared=True,
            mesh_out=out,
        )

    tet = {}
    model = solve(nu, tet)
    tet["vertices_m"] = trimesh.transform_points(tet["vertices_m"], np.linalg.inv(pose))
    curve = model["curve"]
    fit = estimate(curve, loads, train, hand)
    raw = estimate(curve, loads, train, np.zeros_like(hand))
    for row in measurements:
        if row["role"] == "fit":
            one = estimate(curve, loads, np.array([row["relative_mm"]]), hand)
            row.update(single_E_Pa=one["E_Pa"], at_limit=one["at_limit"])
    sensitivity = []
    flags = ["ν 使用假设区间中点，硬平面仅有一轮，等效 E 只适用于相似加载"]
    if loads[0] < 1:
        flags.append("低载校正按硬桌面 1–3 N 已接触段的平均柔顺性外推，低力段受零漂和速度影响")
    for value in (lo, hi):
        try:
            alt = estimate(solve(value)["curve"], loads, train, hand)
            sensitivity.append(
                {"nu": value, "E_Pa": alt["E_Pa"], "at_limit": alt["at_limit"]}
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            flags.append(f"ν={value} 的敏感性检查失败，{exc}")
    # Change one geometric assumption at a time. No re-selection on the test cycle.
    moved = None
    position = offset + [min(10.0, float(m.extents[0]) * 100.0), 0.0]
    try:
        displaced = estimate(solve(nu, position=position)["curve"], loads, train, hand)
        moved = {
            "offset_mm": position.tolist(),
            "E_Pa": displaced["E_Pa"],
            "at_limit": displaced["at_limit"],
        }
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        flags.append(f"偏心复核失败，{exc}")
    singles = [v["single_E_Pa"] for v in measurements if v["role"] == "fit"]
    if len(singles) < 2 or max(singles) > 2 * min(singles):
        flags.append("独立拟合轮不足或分轮 E 相差超过两倍，材料初值可信度低")
    if any(
        v["recovery"] is None or v["recovery"]["unload_minus_load_1N_mm"] is None
        for v in measurements
    ):
        flags.append("部分轮次未完整记录卸载至 1 N，不能判断恢复程度")
    if fit["at_limit"]:
        flags.append("拟合达到有限元覆盖或参数边界，请勿直接采用")
    if porous:
        flags.append("多孔包络使用可压缩 Neo-Hookean 大变形拟合，转入共旋模型为近似")
    if test is None:
        flags.append("无可用留出轮")
    spread = np.ptp(train[:, -1])
    if spread > 0.35 * train[:, -1].mean():
        flags.append("重复轮行程差异大")
    if max(raw["E_Pa"], fit["E_Pa"]) > 1.5 * min(raw["E_Pa"], fit["E_Pa"]):
        flags.append("对硬平面校正敏感")
    stats = {
        "E_candidate_Pa": fit["E_Pa"],
        "E_no_correction_Pa": raw["E_Pa"],
        "E_fit_cycles": len(train),
        "E_fit_mae_mm": fit["fit_mae_mm"],
        "E_test_mae_mm": test_mae(fit["predicted_mm"], test),
        "no_correction_test_mae_mm": test_mae(raw["predicted_mm"], test),
        "repeat_test_mae_mm": test_mae(train.mean(0), test),
        "E_repeat_ratio": max(singles) / min(singles),
        "E_status": "boundary" if fit["at_limit"] else "conditional",
        "E_load_range_N": loads[[0, -1]].tolist(),
    }
    r["summary"].update(stats)
    r["model"] = dict(
        model, law="compressible_neo_hookean" if porous else "linear_corotated"
    )
    r["indentation"] = dict(
        **fit,
        controls=[table["dataset"]],
        load_N=loads.tolist(),
        hand_mm=hand.tolist(),
        train_mm=train.tolist(),
        test_mm=None if test is None else test.tolist(),
        cycle_travel=measurements,
        proxy_volume_m3=volume,
        uncorrected_mm=raw["predicted_mm"],
        displaced=moved,
        nu_sensitivity=sensitivity,
        flags=flags,
    )
    return surface, tet


def calibrate(report, ds):
    table = reference(ds)
    report["shared_reference"] = table
    for path in [Path(__file__), Path(__file__).with_name("elastic.py")]:
        report["hashes"][str(path.relative_to(ROOT))] = digest(path)
    artifacts = {}
    for r in report["results"]:
        if r["summary"]["body"] != "soft" or "mesh" not in r:
            continue
        print(r["name"], "硬平面校正与有限元反演", flush=True)
        try:
            artifacts[r["name"]] = identify(r, table)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            r["issues"].append(f"硬平面标定未通过，{exc}")
            print(r["issues"][-1], flush=True)
    return artifacts
