"""从独立摩擦和按压批次导出带来源的候选物理资产，不修改训练清单。"""

import argparse
import csv
import math
import os
import zipfile
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np

from . import friction, press
from .assets import digest, geometry, initial, positive, simulator
from .friction_reciprocal import evaluate, reconcile
from .harness import reserve
from .phone19 import checked, friction_fit
from .records import INBOX, ROOT, item_name, read, write


def by_name(rows):
    objects = {}
    for row in rows:
        name = item_name(row["name"])
        if name in objects:
            raise ValueError(f"{name} 有多条同类结果，需先按条件分组")
        objects[name] = row
    return objects


def slide(dataset, row, reference, *, placeholder=False):
    ch = row["channels"]["index"]
    pairs = ch["reciprocal"]
    episodes = [(dataset, row)]
    fit = reconcile(friction_fit(episodes), episodes, reference)
    main = evaluate(pairs, reference)
    primary = evaluate(ch.get("primary_pairs", []), reference)
    interrupted = evaluate(ch.get("interrupted_pairs", []), reference)
    # Report patch drift for the contacts used in the direction fit, not
    # the differently screened subset used in the travel-only diagnostic.
    retained = {q["group"] for q in pairs if not q["reject"]}
    gaps = [
        p["cop_gap_mm"]
        for p in ch["window_fit"]["travel"]["pairs"]
        if p["group"] in retained
    ]
    gap = float(np.median(gaps)) if gaps else None
    notes = []
    mu = fit["mu_k_candidate"]
    method = fit["method"]
    groups = fit["groups_used"]
    # For a new object there is no published parameter to defend. A value
    # close to the generic baseline can still have independent repeat support.
    baseline_tie = (
        placeholder
        and method == "direction"
        and main["status"] == "repeat"
        and not fit["adopt"]
    )
    if baseline_tie:
        notes.append("组内可重复，但相对通用初值未改善方向预测")
    if not fit["adopt"] and not baseline_tie:
        # A single same-contact reversal can seed simulation only. Require a
        # shear reversal, leave timestamps shifted in both directions and
        # reject agreement manufactured by substituting a default coefficient.
        good = [p for p in pairs if not p["reject"]]
        if len(good) == 1 and fit["evidence"] != "conflict":
            a, b = np.array(good[0]["forces"])
            if (
                a[:2] @ b[:2] < 0
                and primary["mu"]
                and abs(primary["mu"] / good[0]["mu"] - 1) < 0.2
            ):
                mu = good[0]["mu"]
                method = "single_reversal"
                groups = 1
        if method != "single_reversal":
            raise ValueError(f"{row['name']} 没有通过筛选的摩擦候选，请查看分段报告")
        notes.append("仅一组有效往返，无法逐组留出，仅供试用")
    if gap is not None and gap > 5:
        notes.append(f"往返压力中心距离中位数 {gap:.1f} mm，接触法向可能变化")
    if (
        primary.get("mu")
        and main.get("mu")
        and abs(primary["mu"] / main["mu"] - 1) > 0.15
    ):
        notes.append("光流区域变化影响显著")
    local = fit["sources"][0]["matched_blocks"]
    if len(local) >= 2 and method != "local" and abs(np.median(local) / mu - 1) > 0.25:
        notes.append(
            f"局部配对 {len(local)} 组，中位数 {np.median(local):.3f}，与整段方向法有分歧"
        )
    if interrupted["n"] >= 3 and abs(interrupted["mu"] / mu - 1) > 0.15:
        notes.append(f"轻载及邻近接触对照 {interrupted['mu']:.3f}，结果随筛选变化")
    if method == "local" and main.get("mu") and abs(main["mu"] / mu - 1) > 0.12:
        notes.append(f"整段方向法为 {main['mu']:.3f}，此处采用接触位置匹配的局部值")
    if main["n"] >= 3 and np.ptp(main["values"]) > 0.75 * main["mu"]:
        notes.append("往返组间范围较宽")
    return {
        "dataset": dataset,
        "episode": row["episode"],
        "method": method,
        "groups": groups,
        "mu": positive(mu, "mu"),
        "baseline": reference,
        "generic_baseline": placeholder,
        "repeat": bool((fit["adopt"] or baseline_tie) and groups >= 3),
        "review": notes,
        "primary": primary,
        "consensus": main,
        "light_contact": interrupted,
        "median_cop_gap_mm": gap,
        "local_values": local,
        "direction_pairs": pairs,
        "mu_static": None,
        "mu_table": None,
    }


def material(row, mesh, mass):
    s = row["summary"]
    if (
        s["body"] != "soft"
        or row["mesh"]["sha256"] != mesh["sha256"]
        or not math.isclose(s["mass_g"], mass * 1000)
        or s.get("E_status") not in ("conditional", "equivalent_shell")
        or s.get("E_fit_cycles", 0) < 2
        or s.get("E_test_mae_mm") is None
    ):
        raise ValueError(f"{row['name']} 缺少同版网格、质量或可交叉检查的按压数据")
    nu = s["nu_assumed"]
    limits = row.get("nu_range")
    if not 0 <= nu < 0.5 or (limits and not 0 <= limits[0] <= nu <= limits[1] < 0.5):
        raise ValueError("ν 范围无效")
    params = {"E_Pa": positive(s["E_candidate_Pa"], "E_Pa"), "nu": nu}
    info = {
        k: row[k]
        for k in ("summary", "indentation", "response", "issues", "setup", "nu_range")
    }
    info["cycles"] = [
        {
            k: c.get(k)
            for k in ("dataset", "episode", "cycle", "role", "fit_start_s", "excluded")
        }
        for c in row["cycles"]
    ]
    info["core_volume_fraction"] = row.get("core_volume_fraction")
    return params, info


def combine(slides, presses, meshes):
    items = by_name(slides["results"])
    assets = by_name(meshes["results"])
    measured = by_name(presses["results"])
    if not items or set(assets) != set(items) or presses.get("rejected"):
        raise ValueError("请核对外观批次、摩擦记录和未通过的按压记录")
    expected = [(e["name"], e["episode"]) for e in slides["settings"]["episodes"]]
    if expected != [(r["name"], r["episode"]) for r in items.values()]:
        raise ValueError("摩擦批次不完整")
    soft = {
        n for n in items if read(INBOX / n / "object.json").get("body_type") == "soft"
    }
    if soft != set(measured):
        raise ValueError(f"软体与按压记录不匹配 {sorted(soft ^ set(measured))}")
    results = []
    for name, row in items.items():
        version = item_name(assets[name]["id"])
        if not version.startswith(name + "_v"):
            raise ValueError("网格版本不匹配")
        folder = ROOT / "outputs/phone_mesh" / version
        mesh, _ = geometry(name, folder)
        visual = folder / "asset" / (name + ".glb")
        prior, mass = initial(name, mesh)
        if prior["model"] and prior["model"] != (
            "fem" if press.policy(name)["body"] == "soft" else "rigid"
        ):
            raise ValueError(f"{name} 声明类型与项目划分不一致")
        if not mass or not prior["model"] or not visual.is_file():
            raise ValueError(f"{name} 缺少质量、类别或 GLB")
        f = slide(
            slides["dataset"],
            row,
            prior["friction"],
            placeholder="friction" in prior["defaults"],
        )
        param = {"model": prior["model"], "mass_kg": mass, "friction": f["mu"]}
        p = None
        flags = []
        if name in soft:
            fields, p = material(measured[name], mesh, mass)
            param.update(fields)
            s = p["summary"]
            if s["E_status"] == "equivalent_shell":
                flags.append("杯壁等效 E 对厚度和压点敏感")
            if (
                s["E_control_min_Pa"]
                and s["E_control_max_Pa"] > 2 * s["E_control_min_Pa"]
            ):
                flags.append("E 对手指参考敏感，优先参考实测力程曲线")
            if (
                s.get("repeat_test_mae_mm") is not None
                and s["repeat_test_mae_mm"] <= s["E_test_mae_mm"]
            ):
                flags.append("行程误差未优于重复轮均值")
        sim = simulator(param, mesh["volume_m3"], mesh["thin_shell"])
        rho = sim["density_kg_m3"]
        if rho > 1800:
            flags.append("等效密度偏高，请核对称重与外形尺寸")
        results.append(
            {
                "name": name,
                "version": version,
                "mesh": mesh,
                "visual_sha256": digest(visual),
                "metadata_sha256": digest(INBOX / name / "object.json"),
                "selected": param,
                "density_kg_m3": rho,
                "mu_repeated": f["repeat"],
                "review": f["review"] + flags,
                "sliding": f,
                "press": p,
                "damage_force_N": None,
                "deformation_limit_pct": None,
                "genesis": sim,
            }
        )
    return results


def link(path, out):
    return quote(os.path.relpath(path, out), safe="/")


def export(out, report, dirs):
    # Preserve the visual surface. Supply the actual simplified solid used
    # for fitting separately, with its own mass-preserving solver density.
    from .elastic import proxy
    from .press_shape import prepare, transform

    for obj in report["objects"]:
        data = obj["press"]
        if not data or obj["mesh"]["thin_shell"]:
            continue
        name = obj["name"]
        setup = data["setup"]
        mesh = geometry(name, ROOT / "outputs/phone_mesh" / obj["version"])[1]
        small, _ = proxy(prepare(mesh, setup))
        small.apply_transform(np.linalg.inv(transform(setup)))
        dest = out / name / "press_proxy.ply"
        dest.parent.mkdir(exist_ok=True)
        small.export(dest)
        obj["press_proxy"] = {
            "file": dest.name,
            "volume_m3": float(small.volume),
            "sha256": digest(dest),
            "genesis": simulator(obj["selected"], float(small.volume)),
        }
        write(dest.with_name("proxy_genesis.json"), obj["press_proxy"]["genesis"])
    write(out / "estimates.json", report)
    rows = []
    compact = []
    with zipfile.ZipFile(
        out / "simulation.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:
        for obj in report["objects"]:
            name = obj["name"]
            folder = ROOT / "outputs/phone_mesh" / obj["version"]
            soft = obj["press"]
            s = soft["summary"] if soft else {}
            p = obj["selected"]
            f = obj["sliding"]
            entry = {
                "name": name,
                "version": obj["version"],
                "model": p["model"],
                "mass_g": round(p["mass_kg"] * 1000, 5),
                "density_kg_m3": round(obj["density_kg_m3"], 2),
                "mu_index": round(p["friction"], 5),
                "groups": f["groups"],
                "method": f["method"],
                "mu_repeated": f["repeat"],
                "E_Pa": p.get("E_Pa"),
                "E_status": s.get("E_status"),
                "E_control_min_Pa": s.get("E_control_min_Pa"),
                "E_control_max_Pa": s.get("E_control_max_Pa"),
                "nu_range": soft["nu_range"] if soft else None,
                "nu_assumed": p.get("nu"),
                "E_test_mae_mm": s.get("E_test_mae_mm"),
                "review": "，".join(obj["review"]),
            }
            compact.append(entry)
            write(out / name / "physics.json", obj)
            write(out / name / "genesis.json", obj["genesis"])
            if obj.get("press_proxy"):
                for f_name in ["press_proxy.ply", "proxy_genesis.json"]:
                    z.write(out / name / f_name, name + "/" + f_name)
            for file in (
                folder / "asset" / (name + ".glb"),
                ROOT / obj["mesh"]["file"],
                out / name / "physics.json",
                out / name / "genesis.json",
            ):
                z.write(file, name + "/" + file.name)
            mark = "复核" if obj["review"] else "重复"
            style = "check" if obj["review"] else "ok"
            if not f["repeat"]:
                mark = "暂用"
            if soft:
                E = p["E_Pa"]
                label = f"{E / 1e6:.1f} MPa" if E >= 1e6 else f"{E / 1e3:.2f} kPa"
                loads = s["E_load_range_N"]
                elastic = f"<td>{label}<small>ν {p['nu']:.2f}（假设）</small></td><td>{s['E_test_mae_mm']:.3f} mm<small>{loads[0]:g}–{loads[1]:g} N</small></td>"
            else:
                elastic = "<td>刚体</td><td>—</td>"
            note = escape(entry["review"]) or "多组重复"
            rows.append(f"""<tr><td><a href="{link(folder / "viewer.html", out)}">{escape(name)}</a><small><a href="{quote(name)}/physics.json">参数</a>　<a href="{quote(name)}/genesis.json">仿真</a></small></td>
<td>{entry["mass_g"]:g} g<small>{entry["density_kg_m3"]:.0f} kg/m³</small></td><td>{f["mu"]:.3f}<small>{f["groups"]} 组 · {"局部" if f["method"] == "local" else "方向"}</small></td>
{elastic}<td><b class="{style}">{mark}</b>{note}</td></tr>""")
        with (out / "parameters.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            w = csv.DictWriter(file, fieldnames=list(compact[0]))
            w.writeheader()
            w.writerows(compact)
        write(
            out / "parameters.json",
            {
                "friction": report["friction"],
                "press": report["press"],
                "notes": report["notes"],
                "objects": compact,
            },
        )
        for file in ("parameters.csv", "parameters.json", "estimates.json"):
            z.write(out / file, file)
    template = Path(__file__).with_suffix(".html").read_text()
    nav = "".join(
        f'<a href="{link(d / "index.html", out)}">{label}</a>'
        for d, label in zip(dirs, ["摩擦逐段", "按压逐轮", "三维外观"], strict=True)
    )
    summary = f"{len(compact)} 件实物　·　{sum(q['mu_repeated'] for q in compact)} 件有重复摩擦证据　·　{sum(q['model'] == 'fem' for q in compact)} 件有按压验证"
    (out / "index.html").write_text(
        template.replace("@NAV@", nav)
        .replace("@SUMMARY@", summary)
        .replace("@ROWS@", "".join(rows))
    )


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("friction")
    parser.add_argument("press")
    parser.add_argument("--meshes", required=True, type=Path)
    parser.add_argument("--hand-profile", type=Path, required=True)
    args = parser.parse_args(argv)
    meshes = read(args.meshes / "summary.json")
    slides = friction.main([item_name(args.friction)])
    presses = press.main(
        [item_name(args.press), "--hand-profile", str(args.hand_profile)]
    )
    fr, pr = checked(slides), checked(presses)
    if pr["reference_sha256"] != digest(args.hand_profile):
        raise ValueError("刚体参考已变化")
    objects = combine(fr, pr, meshes)
    report = {
        "friction": fr["dataset"],
        "press": pr["datasets"],
        "calibrated": False,
        "source_sha256": {
            str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f.name): digest(f)
            for f in (
                slides / "estimates.json",
                presses / "estimates.json",
                args.hand_profile,
                args.meshes / "summary.json",
                Path(__file__),
                Path(__file__).with_name("phone19.py"),
            )
        },
        "notes": [
            "质量取自称重，密度按重建体积折算。摩擦只针对食指滑动。暂用值仅作仿真初值。",
            "E 为指定载荷范围下的等效值。ν 取假设区间中点。仿真配置未做整手回放验证。",
            "未测静摩擦、桌面摩擦及损伤阈值。",
            "若使用实体拟合代理，press_proxy.ply 须搭配 proxy_genesis.json，保持质量不变。",
        ],
        "objects": objects,
    }
    out = reserve("captures_" + fr["dataset"])
    export(out, report, [slides, presses, args.meshes])
    print((out / "index.html").as_uri())
    return out
