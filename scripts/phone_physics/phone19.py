"""汇总 19 件实物的食指滑动、低载按压和可选仿真参数，保留原资产。"""

import argparse
import csv
import json
import os
import zipfile
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np

from risk_mvp.frontend.phone15 import (
    PHONE19_MANIFEST as MANIFEST,
    PHONE19_SOFT_IDS,
    SOFT_TAU_PCT,
    phone_objects,
)

from .assets import digest, simulator
from .friction_reciprocal import reconcile
from .harness import reserve
from .press_shared import solve, test_mae
from .records import ROOT, read, write

SLIDE = (
    "1218_friction",
    "1221_friction",
    "1221_friction_index",
    "1221_friction_index_1",
)
PRESS = (
    "1221_press_index",
    "1221_press_index_1",
    "1221_press_index_2",
    "1221_press_index_4",
)
LABELS = {
    "repeat": "局部多组",
    "limited": "波动或组数不足",
    "two": "两组试用",
    "conflict": "批次冲突",
    "direction": "方向多组",
    "weighted": "位移加权",
    "exploratory": "加权诊断",
    "intermittent": "间歇接触试用",
    "shifted": "触点未匹配",
    "proxy": "仅力比",
    "none": "缺数据",
}


def median(x):
    return float(np.median(x)) if len(x) else None


def friction_fit(episodes):
    """Prefer unshared independent contacts. No slip speed or critical onset measured."""
    local, broad, ratios, sources = [], [], [], []
    for ds, r in episodes:
        win = r["channels"]["index"]["window_fit"]
        sides = [[s["ratio"] for s in side] for side in win["strokes"]]
        mid = [median(x) for x in sides]
        if any(x is not None for x in mid):
            ratios.append(median([x for x in mid if x is not None]))
        # Pairs sharing a contact group are one block, even across several strokes.
        blocks = []
        for p in win["pairs"]:
            v = p["mu"]
            if not v > 0 or max(abs(x - v) for x in p["shift_mu"]) > 0.2 * v:
                continue
            groups = set(p["groups"])
            vals = [v]
            for g, a in blocks.copy():
                if groups & g:
                    groups.update(g)
                    vals.extend(a)
                    blocks.remove((g, a))
            blocks.append((groups, vals))
        sub = [median(v) for _, v in blocks]
        approx = [p["mu"] for p in win["groups"] if p["mu"] is not None]
        local.extend(sub)
        broad.extend(approx)
        sources.append(
            {
                "dataset": ds,
                "episode": r["episode"],
                "strokes": list(map(len, sides)),
                "direction_ratios": mid,
                "matched_blocks": sub,
                "group_angles": approx,
                "local_pairs": len(win["pairs"]),
                "same_group_pairs": sum(
                    p["groups"][0] == p["groups"][1] for p in win["pairs"]
                ),
            }
        )
    level = "none"
    # Broad angular comparisons cannot promote the data to local matches.
    if local or broad:
        if len(local) >= 2 or len(local) >= len(broad):
            values = local
            level = "limited"
        else:
            values = broad
            level = "shifted"
    else:
        values = ratios
        if values:
            level = "proxy"
    center = median(values)
    mad = median([abs(x - center) for x in values])
    drift = None
    if len(values) >= 3:
        drift = (
            max(
                abs(median(values[:k] + values[k + 1 :]) - center)
                for k in range(len(values))
            )
            / center
        )
        if level == "limited" and drift <= 0.20 and mad / center <= 0.20:
            level = "repeat"
    return {
        "evidence": level,
        "mu_k_candidate": center if level not in ("none", "proxy") else None,
        "sensor_ratio_proxy": median(ratios),
        "mu_static": None,
        "mu_table": None,
        "matched_blocks": len(local),
        "group_angles": len(broad),
        "spread_mad": mad,
        "observed_range": [min(values), max(values)] if values else None,
        "max_leave_one_out_change_fraction": drift,
        "sources": sources,
    }


def elastic_fit(row, active):
    s = row["summary"]
    v = row["indentation"]
    train, hand, test = [np.asarray(v[k]) for k in ("train_mm", "hand_mm", "test_mm")]
    if (
        v["test_mm"] is None
        or len(train) != 2
        or s["E_fit_cycles"] != 2
        or s["E_test_mae_mm"] is None
    ):
        raise ValueError(f"{row['name']} 缺少两轮拟合或第三轮对照")
    if not np.isclose(active["nu"], s["nu_assumed"]):
        raise ValueError("原资产与本次泊松比假设不同")
    prev = solve(row["model"], train, hand, active["E_Pa"])
    prev_error = test_mae(prev.get("prior_mm"), test)
    use = (
        s["E_status"] == "conditional"
        and prev_error is not None
        and s["E_test_mae_mm"] < prev_error
    )
    single = [t["single_E_Pa"] for t in v["cycle_travel"] if t["role"] == "fit"]
    flags = v["flags"].copy()
    if max(single) > 2 * min(single):
        flags.append("逐轮拟合 E 相差超过两倍，不能视为实测常数")
    return {
        "fitted_Pa": s["E_candidate_Pa"],
        "previous_Pa": active["E_Pa"],
        "use_fit": bool(use),
        "nu_assumed": s["nu_assumed"],
        "fit_status": s["E_status"],
        "load_N": s["E_load_range_N"],
        "previous_mae_mm": prev_error,
        "fit_mae_mm": s["E_test_mae_mm"],
        "prior_Pa": s["E_prior_Pa"],
        "prior_mae_mm": s["prior_test_mae_mm"],
        "no_correction_mae_mm": s["no_correction_test_mae_mm"],
        "cycles": v["cycle_travel"],
        "contacts": [c.get("contact_source") for c in row["cycles"]],
        "controls": v["controls"],
        "flags": flags,
    }


def reviewed_friction(fit, episodes):
    """A reviewed exception only for the recorded chip. No global threshold change."""
    if fit["evidence"] != "exploratory" or fit["method"] != "travel" or fit["adopt"]:
        return fit
    for ds, r in episodes:
        if (ds, r["episode"], r["name"]) != (
            "1221_friction_index_1",
            12,
            "Crisps",
        ) or ds != fit["best_dataset"]:
            continue
        files = r["sha256"]
        if (
            files.get("tactile_hf/episode_000011.npz")
            != "eb80efb552127b45d8e0ef1799bd39d4621d798a5258c049ed00df80b0575cb7"
            or files.get(
                "videos/chunk-000/observation.images.cam_front/episode_000011.mp4"
            )
            != "7318899615bebd03f3cb16152337720ab1e313951d8b8490a5b10692016f75e7"
        ):
            continue
        if fit["groups_used"] == 3 and round(fit["mu_k_candidate"], 3) == 0.638:
            return dict(
                fit,
                adopt=True,
                evidence="intermittent",
                review="单片薯片间歇接触。按人工复核采用三组加权值，覆盖不足且未优于参考，仅供试用。",
            )
    return fit


def combine(slides, presses):
    by_name = defaultdict(list)
    for ds, report in slides.items():
        if ds != report["dataset"] or len(report["results"]) != len(
            report["settings"]["episodes"]
        ):
            raise ValueError(f"{ds} 摩擦批次不完整")
        for r, c in zip(report["results"], report["settings"]["episodes"], strict=True):
            if (r["name"], r["episode"]) != (c["name"], c["episode"]):
                raise ValueError(f"{ds} 物体或序号不符")
            by_name[r["name"]].append((ds, r))
    soft = {r["name"]: r for r in presses["results"] if r["summary"]["body"] == "soft"}
    objects = phone_objects(MANIFEST, include_unsplit=True)
    catalog = {o["id"]: o for o in read(MANIFEST)["objects"]}
    if len(objects) != 19 or {Path(o["glb"]).stem for o in objects.values()} != set(
        by_name
    ):
        raise ValueError("记录和 19 件实物不一致")
    if set(PHONE19_SOFT_IDS) != {"ph_" + n.lower() for n in soft} or len(soft) != len(
        PHONE19_SOFT_IDS
    ):
        raise ValueError("软体与项目规则不一致")
    result = {}
    for sid, o in objects.items():
        path = ROOT / o["glb"]
        name = path.stem
        if (
            not path.is_file()
            or path.stat().st_size < 1024
            or o["deformable"] != (sid in PHONE19_SOFT_IDS)
        ):
            raise ValueError(f"{name} 资产或分类错误")
        orig = catalog[o["dataset_id"]]["parameters"]
        mass = round(o["mass_g"] * 0.001, 9)
        rho = orig["density_kg_m3"]["value"]
        ref = orig["reference_friction"]["value"]
        f = reconcile(friction_fit(by_name[name]), by_name[name], ref)
        f = reviewed_friction(f, by_name[name])
        use = f["adopt"]
        param = {
            "model": "rigid",
            "mass_kg": mass,
            "friction": f["mu_k_candidate"] if use else ref,
        }
        e = None
        if sid in PHONE19_SOFT_IDS:
            s = soft[name]
            if not (
                np.isclose(s["summary"]["mass_g"], o["mass_g"])
                and np.isclose(s["summary"]["density_kg_m3"], rho)
            ):
                raise ValueError(f"{name} 按压资产与清单不符")
            physics = read(path.parent / "physics.json")
            e = elastic_fit(s, physics.get("press_baseline", physics["estimated"]))
            param.update(
                model="fem",
                E_Pa=e["fitted_Pa"] if e["use_fit"] else e["previous_Pa"],
                nu=e["nu_assumed"],
            )
        if not (mass > 0 and rho > 0 and param["friction"] > 0):
            raise ValueError(f"{name} 物理量无效")
        result[sid] = {
            "name": name,
            "label": o["name"],
            "dataset_id": o["dataset_id"],
            "glb": o["glb"],
            "package_paths": {
                "visual": f"{sid}/{path.name}",
                "surface": f"{sid}/{name}_surface.ply",
                "tetrahedra": f"{sid}/candidate_tets.npz" if e else None,
                "genesis": f"{sid}/genesis.json",
            },
            "mass_g": round(o["mass_g"], 5),
            "density_kg_m3": rho,
            "bbox_mm": o["bbox_mm"],
            "damage_force_N": o["damage_N"],
            "deformation_limit_pct": SOFT_TAU_PCT.get(sid),
            "reference_friction": ref,
            "friction_source": "paired_candidate" if use else "reference",
            "sliding": f,
            "press": e,
            "selected": param,
        }
    return {
        "version": 4,
        "calibrated": False,
        "manifest_sha256": digest(MANIFEST),
        "friction_interface": "XHand index",
        "press_batches": presses["datasets"],
        "slide_episodes": sum(map(len, by_name.values())),
        "press_episodes": len(presses["inputs"]),
        "notes": [
            "质量为称重值，密度由重建体积换算，损伤限值沿用项目设置。",
            "食指滑动按局部多组或逐组留出筛选。近似持平时优先采用多组估计，位移加权须通过同一目标对照。豆腐两组、薯片间歇接触单列试用。未标定静摩擦和桌面摩擦。",
            "E 为条件等效值。ν 沿用假设。第三轮用于筛选，无独立外部验证。",
        ],
        "objects": result,
    }


def export(out, report):
    rows = report["objects"]
    write(out / "interaction_candidates.json", report)
    with (out / "parameters.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "id",
                "name",
                "mass_g",
                "density_kg_m3",
                "model",
                "friction_used",
                "damage_low_N",
                "damage_high_N",
                "friction_source",
                "friction_evidence",
                "mu_k_candidate",
                "ratio_proxy",
                "local_blocks",
                "groups_used",
                "method",
                "near_tie",
                "E_used_Pa",
                "E_fit_Pa",
                "nu_assumed",
                "E_status",
                "previous_mae_mm",
                "fit_mae_mm",
            ]
        )
        for sid, o in rows.items():
            p, f, e = o["selected"], o["sliding"], o["press"] or {}
            writer.writerow(
                [
                    sid,
                    o["name"],
                    o["mass_g"],
                    o["density_kg_m3"],
                    p["model"],
                    p["friction"],
                    *o["damage_force_N"],
                    o["friction_source"],
                    f["evidence"],
                    f["mu_k_candidate"],
                    f["sensor_ratio_proxy"],
                    f["matched_blocks"],
                    f["groups_used"],
                    f["method"],
                    f.get("near_tie", False),
                    p.get("E_Pa"),
                    e.get("fitted_Pa"),
                    p.get("nu"),
                    e.get("fit_status"),
                    e.get("previous_mae_mm"),
                    e.get("fit_mae_mm"),
                ]
            )
    with zipfile.ZipFile(
        out / "phone19.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:
        z.write(MANIFEST.with_name("phone_damage.json"), "phone_damage.json")
        for file in ["interaction_candidates.json", "parameters.csv"]:
            z.write(out / file, file)
        z.writestr(
            "README.txt",
            "\n".join(
                report["notes"]
                + [
                    "按仿真 ID 分目录。GLB 含纹理，PLY 为封闭表面，单位米。软体另附候选四面体。",
                    "genesis.json 为备选设置。刚体的两侧使用相同摩擦值，FEM 按手侧 0.8 换算。",
                    "未运行新抓取验证。请在 interaction_candidates.json 核对每项来源。",
                ]
            ),
        )
        for o in rows.values():
            p = ROOT / o["glb"]
            paths = o["package_paths"]
            for key in ("visual", "surface", "tetrahedra"):
                if not paths[key]:
                    continue
                file = p.with_name(Path(paths[key]).name)
                if file.stat().st_size < 1024:
                    raise ValueError(f"{file.name} 资源缺失")
                z.write(file, paths[key])
            cfg = simulator(
                o["selected"], o["selected"]["mass_kg"] / o["density_kg_m3"]
            )
            z.writestr(paths["genesis"], json.dumps(cfg, indent=2, allow_nan=False))


def render(out, report, paths):
    def link(d, label):
        url = Path(os.path.relpath(d / "index.html", out)).as_posix()
        return f'<a href="{escape(url)}">{escape(label)}</a>'

    def fmt(v):
        return "—" if v is None else f"{v:.3f}"

    objects = report["objects"]
    repeated = sum(
        o["sliding"]["evidence"] in ("repeat", "direction", "weighted")
        for o in objects.values()
    )
    passed = sum(o["friction_source"] == "paired_candidate" for o in objects.values())
    body = []
    soft = []
    for o in objects.values():
        p, f, e = o["selected"], o["sliding"], o["press"]
        name = escape(o["label"].split("（")[0])
        if e:
            readings = " → ".join(f"{c['at_1N_mm']:.1f}" for c in e["cycles"])
            note = "采用拟合" if e["use_fit"] else "保留原值"
            if e["fit_status"] == "history_dependent":
                note += " · 疑似残余形变"
            if any("相差超过两倍" in warning for warning in e["flags"]):
                note += " · 单轮差异大"
            soft.append(f"""<tr><th>{name}</th><td>{e["previous_Pa"] / 1000:.2f}</td>
              <td>{e["fitted_Pa"] / 1000:.2f}</td><td><b>{p["E_Pa"] / 1000:.2f}</b></td>
              <td>{p["nu"]:.2f}</td><td>{readings}</td>
              <td>{fmt(e["previous_mae_mm"])} → {fmt(e["fit_mae_mm"])}</td><td>{note}</td></tr>""")
        used = o["friction_source"] == "paired_candidate"
        status = "采用候选" if used else "保留参考"
        logs = []
        if f["evidence"] in ("two", "intermittent") and used:
            status = "试用候选"
        elif f.get("near_tie") and used:
            status = "近似持平 · 用估计"
        elif f["evidence"] == "direction" and not used:
            status = "参考误差更小"
        for item, check in zip(f["sources"], f["direction_checks"], strict=True):
            ds = item["dataset"]
            pair = " / ".join(fmt(v) for v in item["direction_ratios"])
            validation = ""
            if check["n"] >= 2:
                validation = f"留组力方向误差　参考 {check['reference_angle_deg']:.2f}° → 拟合 {check['median_angle_deg']:.2f}°"
                if check["ranking_sensitive"]:
                    validation += "。删去不同组重算后，优劣会互换"
            travel = check["travel"]
            extra = ""
            if travel["total"]:
                extra = f"<br>位移加权 {travel['n']}/{travel['total']} 组，μ {fmt(travel['mu'])}。往返压心距离（含排除组）{[round(g, 1) for g in travel['cop_gaps_mm']]} mm。"
                if travel["n"] >= 2:
                    extra += f"加权方向的留组误差　参考 {travel['reference_angle_deg']:.2f}° → 加权 {travel['median_angle_deg']:.2f}°。"
                if travel["min_support"] is not None and travel["min_support"] < 0.65:
                    note = f.get("review", "只作诊断。")
                    extra += f"最低覆盖 {travel['min_support'] * 100:.1f}%。{note}"
            same = travel["same_target"]
            if same:
                extra += f"<br>共同 {len(same['groups'])} 组，预测原方向　参考 {same['reference_deg']:.2f}° / 原算法 {same['standard_deg']:.2f}° / 加权 {same['weighted_deg']:.2f}°。"
            for probe in travel["one_way"]:
                direct = "正向" if probe["sign"] == 1 else "反向"
                extra += f"<br>{direct}近中央 {len(probe['groups'])} 趟，按传感器轴 / 指腹曲面法向计算的力比 {probe['axis_ratio']:.3f} / {probe['surface_ratio']:.3f}。仅作诊断。"
            logs.append(f"""<p>{link(paths[ds], ds)} 第 {item["episode"]} 条　正反向 {item["strokes"][0]} / {item["strokes"][1]} 趟　力比 {pair}　
            局部配对 {item["local_pairs"]} 对，其中同组 {item["same_group_pairs"]} 对。局部组值 {[round(v, 3) for v in item["matched_blocks"]]}<br>
            整组方向通过 {check["n"]}/{check["total"]} 组，μ {fmt(check["mu"])}。{validation}{extra}</p>""")
        drift = f["max_leave_one_out_change_fraction"]
        spread = "—" if drift is None else f"{100 * drift:.1f}%"
        body.append(f"""<tr data-filter="{f["evidence"]}"><th><details><summary>{name} <small>{escape(o["name"])}</small></summary>
          <div>{"".join(logs)}去掉一组后，估计中位数最大变化 {spread}。<br>密度 {o["density_kg_m3"]:.1f} kg/m³</div></details></th>
          <td>{o["mass_g"]:.2f}</td><td>{fmt(f["sensor_ratio_proxy"])}</td><td>{fmt(f["mu_k_candidate"])}</td>
          <td>{f["groups_used"]}</td><td>{LABELS[f["evidence"]]}</td><td>{fmt(o["reference_friction"])}</td>
          <td><b>{p["friction"]:.3f}</b></td><td class="{"yes" if used else ""}">{status}</td></tr>""")
    damage = []
    for key, item in read(MANIFEST.with_name("phone_damage.json"))["objects"].items():
        obj = next(o for o in objects.values() if o["dataset_id"] == key)
        if item["range_N"] != obj["damage_force_N"]:
            raise ValueError(f"{key} 损伤范围与复核记录不一致")
        old, new = [
            "–".join(f"{v:g}" for v in values)
            for values in (item["previous_sim_N"], item["range_N"])
        ]
        damage.append(f"""<tr><th>{escape(obj["label"])}</th><td>{old}</td><td><b>{new}</b></td>
        <td>{escape(item["dataset"])} / {item["episode"]} · {item["event_s"]:.2f} s</td>
        <td>{item["preceding"]["peak_N"]:.1f} / {item["preceding"]["three_frame_N"]:.1f}</td>
        <td style="white-space:normal;text-align:left;max-width:340px">{escape(item["observation"])}</td></tr>""")
    template = Path(__file__).with_name("phone19.html").read_text()
    for k, v in {
        "damage": "".join(damage),
        "soft": "".join(soft),
        "rows": "".join(body),
        "press": link(paths["press"], "查看按压记录及力曲线 ↗"),
        "repeated": repeated,
        "passed": passed,
        "episodes": report["slide_episodes"],
    }.items():
        template = template.replace("{{" + k + "}}", str(v))
    (out / "index.html").write_text(template)


def checked(path):
    data = read(path / "estimates.json")
    if not (path / "index.html").is_file():
        raise ValueError(f"没有原始报告 {path}")
    files = data["hashes"].copy()
    if "inputs" in data:
        inputs = [(r["dataset"], r) for r in data["inputs"]]
        mode = "press"
    else:
        inputs = [(data["dataset"], r) for r in data["results"]]
        mode = "friction"
    for ds, r in inputs:
        for name, sha in r["sha256"].items():
            files[f"phone_captures/record/{mode}/{ds}/{name}"] = sha
    for file, sha in files.items():
        target = (ROOT / file).resolve()
        if not target.is_relative_to(ROOT) or digest(target) != sha:
            raise ValueError(f"报告与当前版本不符，请重新计算 {file}")
    return data


def main(argv):
    parser = argparse.ArgumentParser(
        prog="./identify_physics phone19", description=__doc__
    )
    parser.add_argument(
        "--press", type=Path, help="复用已完成的联合按压目录，与 --friction 同用"
    )
    parser.add_argument(
        "--friction", type=Path, nargs="+", help="复用四个完整的摩擦报告目录"
    )
    a = parser.parse_args(argv)
    if os.getenv("FRONTEND_HOLDOUT") != "1":
        raise ValueError("19 件中包含留出物体，需 FRONTEND_HOLDOUT=1")
    if bool(a.press) != bool(a.friction):
        parser.error("--press 和 --friction 必须一起提供")
    if not a.press:
        from . import friction, press

        a.friction = [friction.main([ds]) for ds in SLIDE]
        a.press = press.main([PRESS[0], "--join", *PRESS[1:]])
    presses = checked(a.press)
    paths = {"press": a.press}
    slides = {}
    for path in a.friction:
        data = checked(path)
        slides[data["dataset"]] = data
        paths[data["dataset"]] = path
    if (
        len(a.friction) != len(SLIDE)
        or set(slides) != set(SLIDE)
        or tuple(presses["datasets"]) != PRESS
    ):
        raise ValueError("19 件所需批次不匹配")
    report = combine({ds: slides[ds] for ds in SLIDE}, presses)
    out = reserve("phone19")
    write(
        out / "provenance.json",
        {
            ds: {"folder": d.name, "sha256": digest(d / "estimates.json")}
            for ds, d in paths.items()
        },
    )
    export(out, report)
    render(out, report, paths)
    print((out / "index.html").as_uri())
    return out
