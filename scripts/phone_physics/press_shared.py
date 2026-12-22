"""Cross-object calibration of *apparent* travel. No absolute pad strain assumed."""

import numpy as np
from scipy.spatial.transform import Rotation

from .assets import digest, geometry
from .press_fit import crossing
from .records import ROOT, read

# Use a common low-load section before large roll, collapse and secondary contact.
LOADS = np.linspace(1.0, 3.0, 9)
E_GRID = np.geomspace(0.002, 2.0, 501)  # MPa


def travel(c):
    """First crossing on the monotone loading branch. No extrapolation."""
    x, f = np.asarray(c["xy"]).T
    if f[0] >= LOADS[0] or f[-1] < LOADS[-1] or c["zero_std_N"] * 3 >= LOADS[0]:
        return None
    d = np.array([crossing(f, x, l)[0] for l in LOADS])
    if np.count_nonzero((x >= d[0]) & (x <= d[-1])) < 3:
        return None
    return d - d[0]


def same_protocol(r, record):
    if any(r[k] != record[k] for k in ("finger", "rate_mm_s", "steps_mm")):
        return False
    base = next(
        c["rotation"] for c in r["cycles"] if c["role"] == "fit" and "excluded" not in c
    )
    return (
        np.degrees(
            Rotation.from_matrix(
                np.array(base) @ np.array(record["rotation"]).T
            ).magnitude()
        )
        <= 5.0
    )


def build_reference(results):
    """One vote per training object and protocol. Never consult a test cycle."""
    rows = []
    for r in results:
        if r["summary"]["split"] != "train" or r["summary"]["body"] != "rigid":
            continue
        fit = [c for c in r["cycles"] if c["role"] == "fit" and "excluded" not in c]
        vals = [v for c in fit if (v := travel(c)) is not None]
        if not vals:
            continue
        rows.append(
            {
                **{k: r[k] for k in ("name", "finger", "rate_mm_s", "steps_mm")},
                "rotation": fit[0]["rotation"],
                "n": len(vals),
                "mm": np.median(vals, axis=0).tolist(),
            }
        )
    return {"version": 1, "load_N": LOADS.tolist(), "controls": rows}


def matched_controls(r, bank):
    if bank.get("version") != 1 or bank.get("load_N") != LOADS.tolist():
        raise ValueError("共享参考版本或载荷不匹配")
    ref = {}
    for a in bank["controls"]:
        if a["name"] == r["name"] or not same_protocol(r, a):
            continue
        mm = np.array(a["mm"])
        if (
            mm.shape != LOADS.shape
            or not np.isfinite(mm).all()
            or abs(mm[0]) > 1e-6
            or np.any(np.diff(mm) < 0)
        ):
            raise ValueError("共享行程无效")
        ref[a["name"]] = mm
    return ref


def solve(model, train, hand, prior=None):
    """Fit E by relative travel at fixed loads. The preload offset cancels."""
    d, f = np.vstack(([0.0, 0.0], np.asarray(model["curve"])[:, :2])).T
    grid = E_GRID[E_GRID * f[-1] >= LOADS[-1]]
    if not len(grid):
        raise ValueError("有限元曲线不覆盖载荷")

    def predicted(e):
        u = np.interp(LOADS / e[:, None], f, d)
        return u - u[:, 0, None] + hand

    pred = predicted(grid)
    mae = np.abs(pred[:, None, 1:] - train[None, :, 1:]).mean((1, 2))
    # Two repeats often leave a flat L1 optimum. Break ties by centering the
    # prediction between them, without consulting the validation curve.
    residual = pred[:, None, 1:] - train[None, :, 1:]
    tied = np.flatnonzero(mae <= mae.min() + 1e-9)
    k = int(tied[np.mean(residual[tied] ** 2, axis=(1, 2)).argmin()])
    result = {
        "E_candidate_Pa": float(grid[k] * 1e6),
        "fit_mae_mm": float(mae[k]),
        "at_limit": k in (0, len(grid) - 1),
        "predicted_mm": pred[k].tolist(),
    }
    if prior is not None and f[-1] * prior / 1e6 >= LOADS[-1]:
        result["prior_mm"] = predicted(np.array([prior / 1e6]))[0].tolist()
    return result


def test_mae(pred, test):
    if pred is None or test is None:
        return None
    return float(np.abs(np.asarray(pred)[1:] - test[1:]).mean())


def identify(r, bank, hashes):
    """Only material candidates. Do not write E, nu or damage parameters to assets."""
    from .press_fem import template

    ref = matched_controls(r, bank)
    readings = []
    measures = {c["role"]: [] for c in r["cycles"]}
    for c in r["cycles"]:
        if "excluded" in c:
            continue
        d = travel(c)
        if d is not None:
            measures[c["role"]].append(d)
            x, f = np.asarray(c["xy"]).T
            readings.append(
                {
                    "episode": c.get("episode"),
                    "dataset": c.get("dataset"),
                    "cycle": c.get("cycle"),
                    "role": c["role"],
                    "at_1N_mm": float(crossing(f, x, LOADS[0])[0]),
                    "span_mm": float(d[-1]),
                }
            )
    if not measures["fit"]:
        raise ValueError("缺少覆盖 1–3 N 的开发轮")
    train = np.array(measures["fit"])
    test = next(iter(measures.get("test", [])), None)
    use = len(ref) >= 2
    hand = np.median(list(ref.values()), axis=0) if use else np.zeros(len(LOADS))
    priorfile = ROOT / "configs/phone_physics/priors" / (r["name"] + ".json")
    prior = None
    if priorfile.is_file():
        hashes[str(priorfile.relative_to(ROOT))] = digest(priorfile)
        prior = read(priorfile).get("E_Pa")
    model = r["model"]
    fit = solve(model, train, hand, prior)
    zero = solve(model, train, np.zeros_like(hand))
    leave = {}
    if len(ref) > 2:
        for name in ref:
            other = np.median([v for k, v in ref.items() if k != name], axis=0)
            leave[name] = solve(model, train, other)["E_candidate_Pa"]
    changes = []
    failed_sensitivity = []
    _, m = geometry(r["name"])
    from .press_shape import prepare

    m = prepare(m, r.get("setup", {}))
    for nu in r.get("nu_range") or [
        max(0.01, model["nu"] - 0.08),
        min(0.46, model["nu"] + 0.08),
    ]:
        try:
            alt = template(
                m,
                nu,
                model["radius_mm"],
                offset_mm=model.get("offset_mm", [0.0, 0.0]),
                depths=np.asarray(model["curve"])[:, 0],
            )
            q = solve(alt, train, hand)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as err:
            # A failed off-nominal branch does not invalidate the nominal fit.
            failed_sensitivity.append({"nu": nu, "reason": str(err)})
            continue
        changes.append(
            {
                "nu": nu,
                "E_candidate_Pa": q["E_candidate_Pa"],
                "fit_mae_mm": q["fit_mae_mm"],
                "at_limit": q["at_limit"],
            }
        )
    flags = ["ν 沿用假设值", "球形压头、均质材料和压入位置均为近似"]
    flags.extend(
        f"ν={x['nu']:.2f} 敏感性检查失败，{x['reason']}" for x in failed_sensitivity
    )
    if not use:
        flags.append("同条件刚体参考不足两个，采用刚性指尖近似")
    if fit["at_limit"]:
        flags.append("候选落在搜索或求解边界")
    if test is None:
        flags.append("本区间无可用留出轮")
    if np.any(np.diff(train.mean(0) - hand) < -0.25):
        flags.append("校正后存在局部行程反向")
    stats = {
        "E_candidate_Pa": fit["E_candidate_Pa"],
        "E_prior_Pa": prior,
        "E_no_correction_Pa": zero["E_candidate_Pa"],
        "n_controls": len(ref) if use else 0,
        "E_fit_cycles": len(train),
        "E_fit_mae_mm": fit["fit_mae_mm"],
        "E_test_mae_mm": test_mae(fit["predicted_mm"], test),
        "prior_test_mae_mm": test_mae(fit.get("prior_mm"), test),
        "no_correction_test_mae_mm": test_mae(zero["predicted_mm"], test),
        "repeat_test_mae_mm": test_mae(train.mean(0), test),
        "E_status": "boundary" if fit["at_limit"] else "conditional",
        "E_confidence": "low",
        "E_load_range_N": [float(LOADS[0]), float(LOADS[-1])],
        "E_control_min_Pa": min(leave.values()) if leave else None,
        "E_control_max_Pa": max(leave.values()) if leave else None,
    }
    if leave and max(leave.values()) > 2 * min(leave.values()):
        flags.append("去掉单个刚体参考会使 E 跨越两倍以上，当前结果对手指校正敏感")
    if test is not None:
        for field, reason in [
            ("prior_test_mae_mm", "材料先验"),
            ("no_correction_test_mae_mm", "无校正拟合"),
            ("repeat_test_mae_mm", "重复轮均值"),
        ]:
            if stats[field] is not None and stats[field] <= stats["E_test_mae_mm"]:
                flags.append("未优于" + reason)
    # A review flag is evidence about specimen state, never an input to E fitting.
    if r.get("permanent_set_suspected"):
        flags.append("实物复核提示残余形变。重复轮仅供诊断，不能验证初始状态。")
        stats["E_status"] = "history_dependent"
        r["issues"].append(flags[-1])
    for row, curve in zip(
        (v for v in readings if v["role"] == "fit"), train, strict=True
    ):
        one = solve(model, curve[None], hand)
        row["single_E_Pa"] = one["E_candidate_Pa"]
        row["at_limit"] = one["at_limit"]
    r["summary"].update(stats)
    r["indentation"] = {
        **fit,
        "load_N": LOADS.tolist(),
        "controls": list(ref) if use else [],
        "hand_mm": hand.tolist(),
        "train_mm": train.tolist(),
        "cycle_travel": readings,
        "test_mm": None if test is None else test.tolist(),
        "uncorrected_mm": zero["predicted_mm"],
        "nu_sensitivity": changes,
        "failed_nu_sensitivity": failed_sensitivity,
        "without_control_Pa": leave,
        "flags": flags,
    }


def apply(report, bank=None):
    from .press import policy

    rows = report["results"]
    if bank is None:
        bank = build_reference(rows)
    else:
        # Re-check provenance when a prior export is reused under a new split.
        if bank.get("version") != 1 or bank.get("load_N") != LOADS.tolist():
            raise ValueError("共享参考版本或载荷不匹配")
        for control in bank["controls"]:
            if policy(control["name"]) != {"body": "rigid", "split": "train"}:
                raise ValueError("共享参考仅可使用训练集刚体")
    for r in rows:
        shell = "shell" in r.get("setup", {})
        if r["summary"]["body"] != "soft" or (not shell and "model" not in r):
            continue
        try:
            if shell:
                from .press_shell import identify as shell_fit

                if not r.get("mesh", {}).get("thin_shell"):
                    raise ValueError("指定壳体侧压但网格不符合薄壳条件")
                shell_fit(r, bank)
            else:
                identify(r, bank, report["hashes"])
        except (
            ValueError,
            RuntimeError,
            ImportError,
            OSError,
            np.linalg.LinAlgError,
        ) as e:
            r["issues"].append("压入辨识未通过。" + str(e))
    report["shared_reference"] = bank
