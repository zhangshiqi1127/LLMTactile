"""将每条食指记录关联到一件实物或显式指定的同表面变体。"""

import json
from pathlib import Path

import numpy as np

from scripts.phone_physics.friction_patch import patch_supported, signed
from scripts.phone_physics.friction_reciprocal import evaluate, half_angle

HERE = Path(__file__).resolve().parent
STATUS = {
    "repeat": "组内可重复",
    "limited": "有限往返",
    "single": "仅一组",
    "weak": "弱换向",
    "insufficient": "类比初值",
    "previous": "旧样品",
}


def verify_fit(row):
    """从独立接触组的受力方向复算，防止重复计数、失配或误改汇总表。"""
    fit = row["fit"]
    if fit["mu"] is None:
        if fit["quality"] != "insufficient" or fit["groups"]:
            raise ValueError("无滑动结果时不能标为已测")
        return
    for pairs in (row["pairs"], row["patch_pairs"]):
        if len({p["group"] for p in pairs}) != len(pairs):
            raise ValueError("同一次接触不能重复计入")
        for p in pairs:
            f = np.asarray(p["forces"])
            if f.shape != (2, 3) or not np.allclose(np.linalg.norm(f, axis=1), 1):
                raise ValueError("方向向量无效")
    if fit["method"] == "opposing":
        clean = [p for p in row["pairs"] if not p["reject"]]
        values = [half_angle(*np.asarray(p["forces"])) for p in clean]
        validation = evaluate(row["pairs"], 1.0)
        angle = validation.get("median_angle_deg")
        saved = fit.get("loo_deg")
        if (angle is None) != (saved is None) or (
            angle is not None and not np.isclose(angle, saved)
        ):
            raise ValueError("留出误差与方向记录不符")
        if not np.allclose(values, [p["mu"] for p in clean]) or (
            fit["quality"] != ("single" if len(clean) == 1 else validation["status"])
        ):
            raise ValueError("往返方向与估计结果不一致")
    elif fit["method"] == "projected":
        local = signed(row["patch_pairs"])
        if (
            fit["quality"] != "weak"
            or len(fit["matched_checks"]) != 3
            or not patch_supported({"fit": local, "checks": fit["matched_checks"]})
        ):
            raise ValueError("局部换向证据不足")
        values = local["values"]
    else:
        raise ValueError("滑动估计来源未知")
    if not (
        len(values) == fit["groups"] == len(fit["group_values"]) > 0
        and np.allclose(values, fit["group_values"])
        and np.isfinite(fit["mu"])
        and fit["mu"] > 0
        and np.isclose(np.median(values), fit["mu"], rtol=1e-8)
    ):
        raise ValueError("滑动数值与组记录不符")


def combine(reports, specs):
    """用补录数据替换指定旧条目，保留每批原始编号与采集文件哈希。"""
    base, *extra = reports
    sources = {r["dataset"]: r for r in reports}
    if len(sources) != len(reports) or any(
        r["finger"] != "index" or r["calibrated"] is not False for r in reports
    ):
        raise ValueError("摩擦数据集重复或测量协议不符")
    out = dict(base, results=list(base["results"]))
    out["additional_hashes"] = {r["dataset"]: r["hashes"] for r in extra}
    used = set()
    for name, spec in specs.items():
        if "friction_record" not in spec:
            continue
        ds, ep = spec["friction_record"]
        slot = spec["friction_slot"]
        if (
            ds not in sources
            or ds == base["dataset"]
            or not 1 <= slot <= len(out["results"])
            or slot in used
        ):
            raise ValueError("缺少补录批次或替换位置无效")
        matches = [r for r in sources[ds]["results"] if r["episode"] == ep]
        if len(matches) != 1 or matches[0]["name"] != name:
            raise ValueError("补录编号与物体不符")
        out["results"][slot - 1] = dict(matches[0], dataset=ds)
        used.add(slot)
    assignments(out, specs)
    return out


def assignments(evidence, specs):
    if evidence["finger"] != "index" or evidence["calibrated"] is not False:
        raise ValueError("需要未经绝对标定的食指滑动记录")
    by_name = {}
    seen = set()
    for num, r in enumerate(evidence["results"], 1):
        dataset = r.get("dataset", evidence["dataset"])
        source = (dataset, r["episode"])
        expected = specs.get(r["name"], {}).get(
            "friction_record", [evidence["dataset"], num]
        )
        if dataset != evidence["dataset"] and not evidence.get(
            "additional_hashes", {}
        ).get(dataset):
            raise ValueError("缺少补录摩擦数据的来源")
        if (
            source != tuple(expected)
            or specs.get(r["name"], {}).get("friction_slot", num) != num
            or source in seen
            or r["failed_reads"]
            or not r["samples"]
            or not r["frames"]
        ):
            raise ValueError("条目缺失或触觉不完整")
        seen.add(source)
        verify_fit(r)
        for name in [r["name"], *r.get("shared_with", [])]:
            if name in by_name or name not in specs or specs[name].get("previous"):
                raise ValueError("摩擦来源重复、对象未知或覆盖旧样品")
            if (
                name != r["name"]
                and specs[name]["surface"] != specs[r["name"]]["surface"]
            ):
                raise ValueError("两种表面不能共享记录")
            if r.get("zone") not in (
                {x[0] for x in specs[name]["zones"]}
                if specs[name].get("zones")
                else {None}
            ):
                raise ValueError("接触区域与物体不一致")
            by_name[name] = r
    expected = {n for n, s in specs.items() if not s.get("previous")}
    if expected != set(by_name):
        raise ValueError("未覆盖全部新增实物，请检查共享关系")
    return by_name


def contact_fit(prior, row, name, dataset):
    """保留类比初值与独立来源。其他区域不继承整件标量。"""
    if row is None or row["fit"]["mu"] is None:
        return prior
    fit = row["fit"]
    reference = (
        evaluate(row["pairs"], prior["mu"]) if fit["method"] == "opposing" else {}
    )
    notes = list(fit["notes"])
    if row.get("shared_with"):
        notes.append("仅确认外壳，采集时的装量未核实")
    if row.get("zone"):
        notes.append("按视频推断接触区域，仅适用于" + row["zone"])
    return {
        "family": prior["family"],
        "kind": "index_shared" if name != row["name"] else "index_sliding",
        "source": "sliding.json",
        "dataset": row.get("dataset", dataset),
        "episode": row["episode"],
        "recorded_as": row["name"],
        "zone": row.get("zone"),
        "mu": fit["mu"],
        "method": fit["method"],
        "quality": fit["quality"],
        "groups": fit["groups"],
        "observed_range": fit["range"],
        "notes": notes,
        "loo_relative": fit["loo_relative"],
        "loo_deg": fit["loo_deg"],
        "prior_loo_deg": reference.get("reference_angle_deg"),
        "calibrated": False,
        "measured_on_this_specimen": not bool(row.get("shared_with")),
        "prior": prior,
    }


def columns(prop, scenario=None):
    prior = prop.get("prior", prop)
    prev = prop["kind"] == "previous_specimen"
    evidence = prop.get("episode")
    origin = (
        f"{prop['dataset']}/{evidence}"
        if evidence
        else "previous_specimen" if prev else " ".join(prior["donors"])
    )
    result = {
        "mu_index_prior": prior["mu"],
        "mu_used": prop["mu"],
        "mu_kind": prop["kind"],
        "mu_sources": origin,
        "mu_quality": prop.get("quality", "previous" if prev else "insufficient"),
        "mu_groups": prop.get("groups"),
        "mu_region": prop.get("zone"),
        "mu_loo_relative": prop.get("loo_relative"),
        "mu_loo_deg": prop.get("loo_deg"),
        "mu_prior_loo_deg": prop.get("prior_loo_deg"),
        "mu_notes": "；".join(prop.get("notes", [])),
    }
    if scenario:
        result.update(mu_used=scenario["mu"], mu_kind=scenario["kind"],
                      mu_sources=scenario["doi"], mu_notes=scenario["note"] + result["mu_notes"])
    return result


def report(target, rows, lookup):
    entries = []
    for r in rows:
        q = lookup.get(r["name"], {})
        entries.append(
            {
                k: v
                for k, v in r.items()
                if k in ("name", "label") or k.startswith("mu_")
            }
            | {
                "episode": q.get("episode"),
                "fit": q.get("fit"),
                "origin": q.get("name"),
            }
        )
    source = (HERE / "sliding_template.html").read_text()
    payload = json.dumps(
        [entries, STATUS], ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    (target / "friction.html").write_text(source.replace("__SLIDES__", payload))
