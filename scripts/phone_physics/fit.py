"""Candidate calibration, data quality gates, and replay scores on untouched grips."""

import numpy as np
from scipy.optimize import least_squares

from .assets import simulator
from .compliance import fit_probes, probe_residual
from .signals import G


def calibrated(p, measurements):
    """Optional separate calibrated experiments, never raw sensor axes by default."""
    fields = {}
    pairs = measurements.get("slip_onset_N", [])
    if pairs:
        a = np.array(pairs, float)
        if (
            a.ndim != 2
            or a.shape[1] != 2
            or len(a) < 2
            or not np.isfinite(a).all()
            or a.min() <= 0
        ):
            raise ValueError("slip_onset_N 需要至少两对正的法向力和临界切向力")
        mu = least_squares(
            lambda x: a[:, 0] * x[0] - a[:, 1],
            [p["friction"]],
            bounds=(0.01, 5),
            loss="soft_l1",
            f_scale=0.1,
        )
        if mu.active_mask[0]:
            raise ValueError("摩擦拟合越界")
        fields["friction"] = float(mu.x[0])
    strain = measurements.get("uniaxial_strain", [])
    if strain:
        if p["model"] != "fem":
            raise ValueError("泊松比测量需要 FEM 模式")
        a = np.array(strain, float)
        if (
            a.ndim != 2
            or a.shape[1] != 2
            or len(a) < 2
            or not np.isfinite(a).all()
            or np.any(a[:, 0] == 0)
        ):
            raise ValueError("uniaxial_strain 需要至少两对轴向、横向应变")
        nu = float(np.median(-a[:, 1] / a[:, 0]))
        if not 0 <= nu < 0.5:
            raise ValueError("泊松比测量越界")
        fields["nu"] = nu
    return fields


def friction_fit(summaries, prior, kind):
    train = []
    test = []
    for s in summaries:
        grouped = {}
        for r in s["reviewed"]:
            if r["kind"] == kind:
                grouped.setdefault((r["partition"], r["bout"]), []).append(r["pair_N"])
        for (role, _), rows in grouped.items():
            (train if role == "fit" else test).append(np.median(rows, axis=0).tolist())
    mu = None
    if len(train) >= 2:
        mu = calibrated(prior, {"slip_onset_N": train})["friction"]

    def score(value):
        if not test or value is None:
            return None
        return float(np.mean([abs(n * value - t) for n, t in test]))

    return {
        "fit_bouts": len(train),
        "check_bouts": len(test),
        "coefficient": mu,
        "check_mae_N": [score(prior["friction"]), score(mu)],
    }


def infer(summaries, prior, measured, geometry, calibration, protocol):
    actions = [e for s in summaries for e in s["actions"]]
    train = [e for e in actions if e["partition"] == "fit"]
    check = [e for e in actions if e["partition"] == "check"]
    vals = {k: prior[k] for k in ("model", "friction", "E_Pa", "nu") if k in prior}
    sources = {
        k: (
            "generic_placeholder" if k in prior.get("defaults", []) else prior["source"]
        )
        for k in vals
    }
    status = []
    pending = []
    sources["model"] = "object.json" if vals["model"] else "missing"
    if not vals["model"]:
        pending.append("请在 object.json 填写 body_type。")
    vals["mass_kg"] = measured
    vals["density_kg_m3"] = (
        None if measured is None else measured / geometry["volume_m3"]
    )
    sources["mass_kg"] = "object.json" if measured is not None else "missing"
    sources["density_kg_m3"] = (
        "mass_over_closed_mesh_volume" if measured is not None else "missing"
    )
    if measured is None:
        pending.append("待填写实测 mass_g，质量和密度留空。")
    for s in summaries:
        if s.get("review"):
            status.append(s["review"]["note"])
    if measured and measured * G < 0.1:
        status.append("物体自重不足 0.1 N，腕力难以分辨。")
    if (
        vals["density_kg_m3"]
        and vals["density_kg_m3"] > 1300
        and prior["model"] == "fem"
    ):
        status.append("等效密度超过 1300 kg/m³，请复核称重与网格定标。")
    if not actions:
        status.append("没有可辨识的接触段。")
    if not check:
        status.append("没有可分离的接触检查段。")
    if not train:
        status.append("没有可用于拟合的接触段。")
    calibration = calibration.copy()
    if prior["model"] != "fem":
        calibration.pop("uniaxial_strain", None)
    fields = calibrated(prior, calibration)
    friction = {k: friction_fit(summaries, prior, k) for k in ("slip_onset", "slide")}
    if "friction" not in fields and friction["slip_onset"]["coefficient"] is not None:
        vals["friction"] = friction["slip_onset"]["coefficient"]
        sources["friction"] = "reviewed_onset"
    elif "friction" not in fields:
        status.append(
            "临界滑移标定不足，接触摩擦沿用先验。单指横移和疑似滑移需要复核。"
        )
    vals.update(fields)
    sources.update({k: "separate_calibration" for k in fields})
    if friction["slide"]["coefficient"] is not None:
        vals["sliding_friction"] = friction["slide"]["coefficient"]
        sources["sliding_friction"] = "reviewed_slide"
        status.append("动摩擦单独保存，未覆盖仿真的单一接触摩擦系数。")
    compliance = None
    lift_only = None
    if prior["model"] == "fem":
        if "nu" not in fields:
            status.append("未标定横向应变，泊松比沿用先验。")
        if prior["rounded"] or "static_compliance" in geometry:
            compliance = fit_probes(train, check, vals["nu"], prior["E_Pa"])
            lift_only = fit_probes(
                [e for e in train if "load_index" in e],
                check,
                vals["nu"],
                prior["E_Pa"],
            )
            if "static_compliance" in geometry:
                status.append(
                    "网格静力夹压使用最接近指距的轴向与 7 mm 载荷尺度，未测实际接触方向。"
                )
            if compliance["accepted"]:
                vals["E_Pa"] = compliance["candidate_Pa"]
                sources["E_Pa"] = (
                    "two_contact_proxy" if prior["rounded"] else "mesh_compression"
                )
                status.append("E 为双指与物体的等效响应，含指垫柔顺性。")
            else:
                status.append(compliance["reason"] + "，未采用拟合 E。")
            for event in actions:
                if "probe" not in event:
                    continue
                p = event["probe"]
                for label, E in [
                    ("prior", prior["E_Pa"]),
                    ("candidate", compliance["candidate_Pa"]),
                ]:
                    if E:
                        p[label + "_gap_mm"] = (
                            np.array(p["gap_mm"]) - probe_residual(p, vals["nu"], E)
                        ).tolist()
        else:
            status.append(
                "未使用实体夹压模型。" + geometry.get("compression_warning", "")
            )
        if vals["E_Pa"] is None:
            sources["E_Pa"] = "missing"
            pending.append("缺 E，需要独立标定或提供材料先验。")
    if prior.get("defaults"):
        status.append("通用占位参数为 " + "、".join(prior["defaults"]) + "。")
    if any(s["saturated_frames"] for s in summaries):
        status.append("有触觉饱和帧，已标记并从相关拟合样本中排除。")
    lifts = [e for s in summaries for e in s["events"]]

    if measured:
        for lift in lifts:
            if lift["normal_proxy_N"] > 0:
                # Only a load demand under ideal lateral pinching. Inclined
                # contacts or support from below invalidate this simplification.
                lift["ideal_pinch_demand"] = float(
                    measured * G / lift["normal_proxy_N"]
                )

    def load_mae(role):
        rows = [e for e in lifts if e["partition"] == role]
        if measured is None or not rows:
            return None
        return float(np.mean([abs(e["load_N"] - measured * G) for e in rows]))

    press = {
        k: [e["stiffness_N_mm"] for e in group if "stiffness_N_mm" in e]
        for k, group in [("fit", train), ("check", check)]
    }
    if press["fit"] or press["check"]:
        status.append(
            "按压斜率只表示腕部力随 TCP 下移的变化，包含手与支撑的影响，未折算为 E。"
        )
    counts = {
        k: {
            kind: sum(e["kind"] == kind for e in group)
            for kind in ("grasp", "press", "slide", "slip", "touch")
        }
        for k, group in [("fit", train), ("check", check)]
    }
    diag = {
        "slide_diagnostic": {
            k: [
                e["motion"]["apparent_ratio"]
                for e in group
                if "apparent_ratio" in e.get("motion", {})
            ]
            for k, group in [("fit", train), ("check", check)]
        },
        "protocol": protocol,
        "counts": counts,
        "friction": friction,
        "compliance": compliance,
        "lift_only": lift_only,
        "press_N_mm": press,
        "lifts": len(lifts),
        "load_check_mae_N": load_mae("check"),
        "load_fit_mae_N": load_mae("fit"),
    }
    return {
        "estimated": vals,
        "sources": sources,
        "diagnostics": diag,
        "warnings": pending + status,
        "pending": pending,
        "genesis": None
        if pending
        else simulator(vals, geometry["volume_m3"], geometry.get("thin_shell", False)),
    }
