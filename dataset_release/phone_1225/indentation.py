"""在原始记录所在机器导入按压结果。其他机器仅凭发布文件即可校验和更新参数表。"""

import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

from scripts.phone_physics.assets import digest, simulator

HERE = Path(__file__).resolve().parent
FILES = {"press_proxy": "press_proxy.ply", "candidate_tets": "candidate_tets.npz"}
COLUMNS = (
    "E_Pa",
    "nu_assumed",
    "nu_low",
    "nu_high",
    "E_method",
    "E_test_mae_mm",
    "proxy_density_kg_m3",
)


def read(p):
    return json.loads(p.read_text())


def validate(folder, item):
    """检查原始外观、压入表面、四面体和条件力学模型是否配套。"""
    name = folder.name
    for fn, sha in item["files"].items():
        if digest(folder / fn) != sha:
            raise ValueError(name + " 力学网格与按压记录不符")
    m = trimesh.load(folder / FILES["press_proxy"], process=False)
    with np.load(folder / FILES["candidate_tets"], allow_pickle=False) as z:
        v, t = z["vertices_m"], z["tetrahedra"]
    if (
        not m.is_volume
        or t.ndim != 2
        or t.shape != (item["elements"], 4)
        or t.min() < 0
        or t.max() >= len(v)
        or not np.isfinite(v).all()
    ):
        raise ValueError(name + " 力学网格无效")
    vol = np.linalg.det(v[t[:, 1:]] - v[t[:, :1]]) / 6
    if not (
        vol.min() > 0
        and abs(vol.sum() / m.volume - 1) < 0.001
        and np.allclose(m.bounds, [v.min(0), v.max(0)], atol=1e-7)
        and np.isclose(m.volume, item["fit"]["proxy_volume_m3"], rtol=1.0e-6, atol=0)
    ):
        raise ValueError(name + " 四面体体积或位置不符")
    return m


def import_report(folder):
    result = read(folder / "estimates.json")
    config = result["settings"]
    spec = read(HERE / "sources.json")["items"]
    soft = {k for k in spec if read(HERE / k / "object.json")["body_type"] == "soft"}
    data = read(HERE / "press.json")
    ds = result["dataset"]
    expected = {
        k for k in soft if spec[k].get("press_record", [data["dataset"]])[0] == ds
    }
    active = [r for r in result["results"] if r["name"] in soft]
    if (
        not expected
        or config["dataset"] != ds
        or result["rejected"]
        or len(active) != len(expected)
        or {r["name"] for r in active} != expected
        or result["shared_reference"]["dataset"] != data["plane"]
        or result["shared_reference"]["sha256"] != data["plane_sha256"]
    ):
        raise ValueError("按压结果未覆盖相应批次或硬平面参考不一致")
    # 仅更新同来源的软体。保留不同批次同编号记录的原始出处。
    data["objects"] = {k: v for k, v in data["objects"].items() if k in soft}
    group = (
        data
        if ds == data["dataset"]
        else data.setdefault("additional", {}).setdefault(ds, {})
    )
    group.update(config=config, hashes=result["hashes"])
    for source in [data, *data.get("additional", {}).values()]:
        for entry in source["config"]["episodes"]:
            if entry["name"] not in soft:
                source["hashes"].pop(
                    f"phone_captures/{entry['name']}/object.json", None
                )
        source["config"]["episodes"] = [
            c for c in source["config"]["episodes"] if c["name"] in soft
        ]
    for r in active:
        name = r["name"]
        s = r["summary"]
        fit = r["indentation"]
        ep = r["cycles"][0]["episode"]
        row = next(c for c in config["episodes"] if c["episode"] == ep)
        origin = next(c for c in result["inputs"] if c["episode"] == ep)
        if (
            row["name"] != name
            or spec[name].get("press_record", [data["dataset"], ep]) != [ds, ep]
            or s["E_status"] != "conditional"
            or fit["at_limit"]
            or s["E_fit_cycles"] < 2
            or s["E_test_mae_mm"] is None
            or [c["role"] for c in fit["cycle_travel"]] != ["fit", "fit", "test"]
            or digest(HERE / name / (name + "_surface.ply")) != r["mesh"]["sha256"]
            or read(HERE / name / "object.json")["mass_g"] != s["mass_g"]
        ):
            raise ValueError(name + " 缺少完整重复、留出核验或匹配的实物网格")
        model = r["model"]
        item = {
            **({"dataset": ds} if ds != data["dataset"] else {}),
            "episode": ep,
            "notes": row["notes"],
            "nu": r["nu_assumed"],
            "nu_range": r["nu_range"],
            "mesh_sha256": r["mesh"]["sha256"],
            "mass_g": s["mass_g"],
            "rate_mm_s": r["rate_mm_s"],
            "radius_mm": r["radius_mm"],
            "record_sha256": origin["sha256"],
            "elements": model["elements"],
            "law": model["law"],
            "solver_stop": model["stop"],
            "unit_curve_mm_N_per_MPa": [v[:2] for v in model["curve"]],
            "summary": {
                k: v
                for k, v in s.items()
                if k.startswith(("E_", "repeat_test", "no_correction"))
                and v is not None
            },
            "fit": fit,
            "issues": r["issues"],
            "files": {fn: digest(folder / name / fn) for fn in FILES.values()},
        }
        validate(folder / name, item)
        data["objects"][name] = item
    if set(data["objects"]) != soft:
        raise ValueError("其他批次按压结果不全")
    for name in expected:
        for fn in FILES.values():
            shutil.copyfile(folder / name / fn, HERE / name / fn)
    (HERE / "press.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def apply(folder, phys, row, report):
    """保留全分辨率密度，另给实际参与反演的简化网格配套密度与惯量。"""
    name = folder.name
    item = report["objects"][name]
    if (
        item["mesh_sha256"] != phys["mesh"]["sha256"]
        or item["mass_g"] != row["mass_g"]
        or phys["body_type"] != "soft"
        or item["fit"]["at_limit"]
    ):
        raise ValueError(name + " 按压对象不匹配或拟合触及边界")
    m = validate(folder, item)
    ident = phys["genesis"]["identification"]
    fit, s = item["fit"], item["summary"]
    E, nu = fit["E_Pa"], item["nu"]
    low, high = item["nu_range"]
    if not (
        0 < E < np.inf
        and 0 < low < nu < high < 0.5
        and np.isclose((low + high) / 2, nu)
    ):
        raise ValueError(name + " 弹性参数无效")
    chosen = phys["selected"]
    chosen.update(model="fem", E_Pa=E, nu=nu)
    mass = chosen["mass_kg"]
    dataset = item.get("dataset", report["dataset"])
    group = report if dataset == report["dataset"] else report["additional"][dataset]
    entry = next(x for x in group["config"]["episodes"] if x["name"] == name)
    if group["config"]["dataset"] != dataset or entry["episode"] != item["episode"]:
        raise ValueError(name + " 按压来源与记录不一致")
    shell = "ring_stride" in entry.get("setup", {})
    ident["press"] = {
        "dataset": dataset,
        "episode": item["episode"],
        "assumed_nu_range": [low, high],
        "reference": report["plane"],
        "law_fit": item["law"],
        "load_N": s["E_load_range_N"],
        "test_mae_mm": s["E_test_mae_mm"],
        "fit_cycle_E_Pa": [
            v["single_E_Pa"] for v in fit["cycle_travel"] if v["role"] == "fit"
        ],
        "calibrated_material": False,
        "notes": item["notes"],
        "flags": fit["flags"],
    }
    phys["genesis"] = simulator(chosen, phys["mesh"]["volume_m3"], shell) | {
        "identification": ident
    }
    proxy = simulator(chosen, m.volume, shell)
    proxy["identification"] = dict(
        ident,
        distribution="uniform_volume",
        center_of_mass_m=m.center_mass.tolist(),
        inertia_at_com_kg_m2=(m.moment_inertia * mass / m.volume).tolist(),
    )
    proxy["mesh"] = {**FILES, "sha256": item["files"]}
    phys["notes"] = [
        v for v in phys["notes"] if not v.startswith(("暂用刚体。", "等效 E 来自"))
    ]
    phys["notes"].append(
        "等效 E 来自食指按压，ν 为假设区间中点。四面体请配用 proxy_genesis.json。"
        + item["notes"]
    )
    row.update(
        model="fem",
        E_Pa=E,
        nu_assumed=nu,
        nu_low=low,
        nu_high=high,
        E_method=dataset + "/" + str(item["episode"]),
        E_test_mae_mm=s["E_test_mae_mm"],
        proxy_density_kg_m3=proxy["density_kg_m3"],
    )
    row["paths"].update(
        {
            k: f"{name}/{f}"
            for k, f in {**FILES, "proxy_genesis": "proxy_genesis.json"}.items()
        }
    )
    row["warnings"] = [
        v for v in row["warnings"] if not v.startswith(("暂用刚体。", "等效 E 来自"))
    ] + [phys["notes"][-1]]
    return proxy


def page(base, entries, report):
    content = json.dumps(
        {
            "press": report["objects"],
            "dataset": report["dataset"],
            "labels": {r["name"]: r["label"] for r in entries},
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    template = (HERE / "press_template.html").read_text()
    (base / "press.html").write_text(template.replace("/*REPORT*/", content))
