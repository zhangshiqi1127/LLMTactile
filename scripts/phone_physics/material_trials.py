"""Independent contact-pair tests and small-strain coupon tests, in N and mm.

One CSV per independently reset experiment. Never treat video frames as trials.
No calls to the robot, and no mutation of asset parameters.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import theilslopes

from .assets import digest
from .records import item_name, read

SLIDE = ("time_s", "normal_N", "tangent_N", "slip_mm")
AXIAL = ("time_s", "force_N", "length_mm", "width_mm")
# Engineering screening tolerances, NOT calibrated confidence probabilities.
TOL = {"mu_s": 0.15, "mu_k": 0.15, "E_Pa": 0.2, "nu": 0.05}


def positive(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not 0 < value < np.inf
    ):
        raise ValueError(f"{name} 应为有限正数")
    return float(value)


def samples(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        if tuple(next(rows, ())) != columns:
            raise ValueError(f"{path.name} 表头应为 {','.join(columns)}")
        data = np.array(list(rows), float)
    if (
        data.ndim != 2
        or data.shape[1] != 4
        or len(data) < 12
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"{path.name} 需要至少 12 个有限四列样本")
    dt = np.diff(data[:, 0])
    if dt.min() <= 0 or dt.max() > 2.5 * np.median(dt):
        raise ValueError(f"{path.name} 时间不递增或采样中断")
    return data


def friction_test(data, df, dx, angle):
    """Detect breakaway from independent relative displacement, not a shear drop."""
    t, n, f, x = data.T
    x = x - np.median(x[:3])
    out = {"values": {}, "issues": []}
    if (n < 10 * df).any() or f.min() < -3 * df or np.ptp(x[:3]) > 3 * dx:
        out["issues"].append("预载或零点不可靠")
        return out
    # Test must start with the interface at rest. Require sustained displacement.
    moving = np.flatnonzero(
        np.convolve((x > 3 * dx).astype(int), np.ones(3), "valid") == 3
    )
    if not len(moving):
        out["issues"].append("未持续起滑")
        if np.max(abs(x)) <= 3 * dx:
            out["stick_ratio_max"] = float(np.max(f / n))
        return out
    k = int(moving[0])
    out["first_motion_s"] = float(t[k])

    # One-frame timing perturbations and normal tilt affect both estimates.
    def add(key, ratios, force):
        v = float(ratios[1])
        if v <= 0 or force < 5 * df:
            out["issues"].append(key + " 切向力不足")
            return
        a = np.arctan(ratios)
        lo = np.tan(max(0.0, a.min() - angle))
        if a.max() + angle >= np.pi / 2:
            out["issues"].append(key + " 法向不确定")
            return
        hi = np.tan(a.max() + angle)
        # Perturb both force components with a conservative minimum normal load.
        eps = (1 + hi) * df / (n.min() - df)
        out[key + "_sensitivity"] = [max(0.0, float(lo - eps)), float(hi + eps)]
        if max(hi - v, v - lo) + eps > TOL[key] * v:
            out["issues"].append(key + " 对同步、测力或法向过敏")
            return
        out["values"][key] = v

    ratio = f / n
    if (
        k >= 6
        and f[:k].max() - np.median(f[:3]) > 5 * df
        and np.ptp(n[:k]) < 0.20 * np.median(n[:k])
        and ratio[k - 3 : k].max() >= 0.95 * ratio[:k].max()
        and np.max(abs(x[:k])) <= 3 * dx
    ):
        add("mu_s", np.array([ratio[:j].max() for j in (k - 1, k, k + 1)]), f[:k].max())
    else:
        out["issues"].append("缺少稳定预载下的起滑前加载")
    # Use central sliding interval only, avoiding acceleration and stopping.
    i, j = k + (len(t) - k) // 4, k + 3 * (len(t) - k) // 4
    if j - i < 5 or x[j] - x[i] < 12 * dx:
        out["issues"].append("持续滑程不足")
        return out
    vel = np.diff(x[i : j + 1]) / np.diff(t[i : j + 1])
    q = ratio[i:j]
    out["speed_mm_s"] = float(np.median(vel))
    if (
        min(vel) <= 0
        or np.std(vel) > 0.2 * np.mean(vel)
        or np.ptp(n[i:j]) > 0.2 * np.median(n[i:j])
        or np.ptp(q) > 0.25 * np.median(q)
    ):
        out["issues"].append("中段未匀速或力不稳定")
    else:
        add(
            "mu_k",
            np.array([np.median(ratio[i + d : j + d]) for d in (-1, 0, 1)]),
            np.median(f[i:j]),
        )
    return out


def axial_test(data, df, dx, area, area_error):
    """Regular specimen only. Track two gauge lengths directly, never pad travel."""
    t, f, length, width = data.T
    out = {"values": {}, "issues": []}
    if (
        min(length.min(), width.min()) <= 0
        or f.min() < -3 * df
        or f[-1] - f[0] <= 10 * df
    ):
        out["issues"].append("标距或载荷不足")
        return out
    axial = 1 - length / length[0]
    transverse = width / width[0] - 1
    if (
        axial[-1] < 0.005
        or axial.max() > 0.05
        or np.ptp(length) <= 15 * dx
        or np.min(np.diff(f)) < -3 * df
        or np.max(np.diff(length)) > 3 * dx
        or f[0] > max(3 * df, 0.1 * f[-1])
    ):
        out["issues"].append("需零载开始、单调加载且小应变可分辨")
        return out
    # Bound the O(n^2) robust slope estimator on high-rate sensor files.
    idx = np.unique(np.linspace(0, len(t) - 1, min(len(t), 250)).astype(int))
    for key, y, noise in [
        ("E_Pa", f * 1e6 / area, df * 1e6 / area),
        ("nu", transverse, dx / width[0]),
    ]:
        slope, intercept, *_ = theilslopes(y[idx], axial[idx])
        err = float(np.quantile(abs(y - intercept - slope * axial), 0.90))
        out[key + "_residual90"] = err
        # Resolve a slope change of the size of the declared tolerance.
        tol = TOL[key] * (abs(slope) if key == "E_Pa" else 1)
        sensitivity = 2 * (noise + abs(slope) * dx / length[0]) / axial[-1]
        if key == "E_Pa":
            if area_error >= area:
                raise ValueError("截面积误差超过面积")
            sensitivity += abs(slope) * area_error / (area - area_error)
        out[key + "_sensitivity"] = float(sensitivity)
        if (
            not np.isfinite(slope)
            or (key == "nu" and not 0 <= slope < 0.5)
            or slope < 0
        ):
            out["issues"].append(key + " 超出模型范围")
        elif sensitivity > tol or err > tol * axial[-1]:
            out["issues"].append(key + " 分辨率不足或响应非线性")
        else:
            out["values"][key] = float(slope)
    return out


def validate(trials, key, verified):
    """Freeze the equal-trial median on fit. Report all failures, including checks."""
    parts = [[r for r in trials if r["split"] == mode] for mode in ("fit", "check")]
    a, b = [
        np.array([r["values"][key] for r in rows if key in r["values"]])
        for rows in parts
    ]
    reasons = []
    if not verified:
        reasons.append("实验条件未核验")
    if len(a) < 3 or len(b) < 2:
        reasons.append("至少需要 3 次拟合和 2 次留出")
    if len(a) + len(b) != len(trials):
        reasons.append("有试次不满足观测条件")
    result = {"fit": len(a), "check": len(b), "reasons": reasons, "repeatable": False}
    if len(a):
        v = float(np.median(a))
        limit = TOL[key] * (1 if key == "nu" else abs(v))
        result.update(candidate=v, fit_range=[float(a.min()), float(a.max())])
        if max(abs(a - v)) > limit:
            reasons.append("跨试次离散过大")
        if len(b):
            result["max_check_abs_error"] = float(max(abs(b - v)))
            if result["max_check_abs_error"] > limit:
                reasons.append("留出误差超限")
    result["repeatable"] = not reasons
    return result


def analyze_trials(path: Path, name: str, rigid=False):
    config = read(path)
    if config["object"] != name or not config["sets"]:
        raise ValueError("核对标定试次与物体名")
    result = []
    ids, hashes, conditions = set(), set(), set()
    for spec in config["sets"]:
        mode, setup = spec["mode"], item_name(spec["setup"])
        if setup == "填写接触面和条件":
            raise ValueError("请用 setup 标明接触面、加载方向和速度")
        if mode not in ("finger", "support", "uniaxial") or (mode, setup) in conditions:
            raise ValueError("标定类型无效或测试条件重复")
        conditions.add((mode, setup))
        elastic = mode == "uniaxial"
        if elastic and rigid:
            raise ValueError("刚体不拟合弹性")
        df = positive(spec["force_error_N"], "force_error_N")
        dx = positive(spec["position_error_mm"], "position_error_mm")
        if not elastic:
            angle = np.deg2rad(positive(spec["normal_error_deg"], "normal_error_deg"))
            if angle >= np.pi / 2:
                raise ValueError("法向误差应小于 90 度")
        trials = []
        for row in spec["trials"]:
            file = path.parent / item_name(row["file"])
            if file.resolve().parent != path.parent.resolve() or file.suffix != ".csv":
                raise ValueError("试次必须为同目录下 CSV")
            data = samples(file, AXIAL if elastic else SLIDE)
            # Reject reused measurements even with reordered paths and new clocks.
            h = hashlib.sha256(np.ascontiguousarray(data[:, 1:]).tobytes()).hexdigest()
            uid = item_name(row["id"])
            if h in hashes or uid in ids or row["split"] not in ("fit", "check"):
                raise ValueError(f"{uid} 试次重复或划分无效")
            hashes.add(h)
            ids.add(uid)
            if elastic:
                r = axial_test(
                    data,
                    df,
                    dx,
                    positive(row["area_mm2"], "area_mm2"),
                    positive(row["area_error_mm2"], "area_error_mm2"),
                )
            else:
                r = friction_test(data, df, dx, angle)
            trials.append(dict(**row, **r, sha256=digest(file)))
        if not trials:
            raise ValueError("每种实验至少提供一次采样")
        keys = ("E_Pa", "nu") if elastic else ("mu_s", "mu_k")
        params = {k: validate(trials, k, spec.get("verified") is True) for k in keys}
        if not elastic and params["mu_s"].get("candidate", np.inf) < params["mu_k"].get(
            "candidate", 0
        ):
            for p in params.values():
                p["repeatable"] = False
                p["reasons"].append("静动摩擦顺序异常，需检查摩擦模型与测量")
        result.append(
            {
                "mode": mode,
                "setup": setup,
                "trials": trials,
                "params": params,
                "verified": spec.get("verified") is True,
                "force_error_N": df,
                "position_error_mm": dx,
                "normal_error_deg": None if elastic else spec["normal_error_deg"],
            }
        )
    return {"sha256": digest(path), "sets": result}


def template(folder):
    """Write a disabled example only. Existing reconstructions keep working."""
    import json

    meta = read(folder / "object.json")
    if meta.get("body_type") not in ("soft", "rigid"):
        raise ValueError("请先核对 object.json 的 body_type")
    sets = []
    for mode in ("finger", "support", "uniaxial"):
        elastic = mode == "uniaxial"
        if elastic and meta["body_type"] == "rigid":
            continue
        spec = {
            "mode": mode,
            "setup": "填写接触面和条件",
            "force_error_N": None,
            "position_error_mm": None,
            "verified": False,
            "trials": [],
        }
        if not elastic:
            spec["normal_error_deg"] = None
        for i in range(1, 6):
            name = f"{mode}-{i}"
            r = {
                "id": name,
                "split": "fit" if i <= 3 else "check",
                "file": name + ".csv",
            }
            if elastic:
                r.update(area_mm2=None, area_error_mm2=None)
            spec["trials"].append(r)
        sets.append(spec)
    path = folder / "calibration/trials.example.json"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with path.open("x", encoding="utf8") as f:
            json.dump(
                {"object": folder.name, "sets": sets}, f, indent=2, ensure_ascii=False
            )
            f.write("\n")
    return path
