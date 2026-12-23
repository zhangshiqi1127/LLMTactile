"""Resolve measured and nominal values into consistent per-geometry simulation inputs."""

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = HERE.relative_to(ROOT)
OUT = HERE / "simulation"
SQUASH = "docs/squash_class_properties_v1.csv"
CONTACTS = str(REL / "interaction_candidates.json")
PRODUCE = {
    "015_peach": "peach",
    "014_lemon": "lemon",
    "018_plum": "plum",
    "new_06": "tomato",
    "new_07": "eggplant",
    "new_08": "pepper",
    "ext_001_mushroom": "mushroom",
    "ext_002_carrot": "carrot",
    "ext_003_corn": "corn",
    "012_strawberry": "strawberry",
    "new_01": "banana",
    "new_02": "apple",
    "new_03": "orange",
    "new_04": "kiwi",
    "new_05": "pear",
}
# Transfer only within a surface family. No test objects, conflicting trials or single passes.
ANALOGS = [
    (
        "果蔬表皮",
        [
            "015_peach",
            "014_lemon",
            "018_plum",
            "new_06",
            "new_07",
            "new_08",
            "ext_002_carrot",
        ],
        ["apple", "banana", "strawberry", "pear"],
    ),
    (
        "印刷纸面",
        ["paper_cup", "new_18"],
        ["biscuit_carton", "coffee_box", "chip_tube"],
    ),
    (
        "硬塑料",
        ["new_12", "ext_008_plastic_bowl"],
        ["shampoo_bottle", "spray_bottle", "thin_plastic_cup"],
    ),
    (
        "金属外表",
        ["005_tomato_soup_can", "new_17"],
        ["aluminum_beverage_can", "pencil_case"],
    ),
]
REVIEW = {
    "new_05": "梨的质量与尺量明显不匹配，复核称重和三轴尺寸。",
    "new_31": "尺量体积小于称重提示的体积，复核三轴和含水状态。",
    "teacup": "杯壁与底厚依赖外观拟合。请复核壁厚，勿用等效密度代表陶瓷。",
    "new_27": "连包装按压，模量对参考物和接触位置敏感。四面体为简化实体。",
    "new_28": "仅一组往返，摩擦暂用。四面体为简化实体。",
    "new_13": "侧压等效模量对壁厚敏感，换厚度须重估。",
    "new_04": "两批滑动冲突，保留参考摩擦。",
    "phone_mini_bread": "可能有不可恢复形变，保留历史等效模量与参考摩擦。",
    "ext_007_empty_can": "照片标注 330 mL，罐径采用同规格估计。旧空罐损伤区间未对含液罐标定。",
    "new_14": "源网格开口，惯性按凸包估算。",
    "new_18": "扫描尺寸与来源质量表的对应关系待核对。",
    "new_23": "杯身材质未确认，保留原接触参考。",
    "new_12": "按闭合状态组合盖与托盘，体积为外包络。分件质量取 USD，未实测。",
    "phone_spray_bottle": "损伤力为坚固类仿真占位。",
    "056_tennis_ball": "空心球惯量按 I=0.55mR² 估算，原碰撞球保持不变。",
}


def read(f):
    return json.loads(f.read_text())


def save(f, x):
    f.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def contact(i, params, observations, target, heldout):
    reference = params["reference_friction"]["value"]
    if target is not None:
        s = target["sliding"]
        mu = target["selected"]["friction"]
        bound = s.get("observed_range")
        if "direction_pairs" in s:
            groups = (
                s["local_values"]
                if s["method"] == "local"
                else [v["mu"] for v in s["direction_pairs"]]
            )
            if groups:
                bound = [min(groups), max(groups)]
        return {
            "value": mu,
            "kind": target["friction_source"],
            "evidence": s["evidence"],
            "observed_range": bound,
            "groups": s.get("groups_used", s.get("groups")),
            "source": CONTACTS,
        }
    for family, targets, names in ANALOGS:
        if i not in targets:
            continue
        donors = {}
        for name in names:
            sid = "ph_" + name
            r = observations[sid]
            if (
                sid in heldout
                or r["friction_source"] != "paired_candidate"
                or r["sliding"].get("groups_used", r["sliding"].get("groups", 0)) < 3
            ):
                raise ValueError("不允许使用留出或单组记录 " + sid)
            donors[sid] = r["selected"]["friction"]
        return {
            "value": statistics.median(donors.values()),
            "kind": "surface_analogy",
            "family": family,
            "donors": donors,
            "donor_span": [min(donors.values()), max(donors.values())],
            "source": CONTACTS,
        }
    return {
        "value": reference,
        "kind": "reference",
        "source": params["reference_friction"]["source"],
    }


def value(params, key):
    return (params.get(key) or {}).get("value")


def adapt(data, interactions):
    sys.path.insert(0, str(ROOT))
    from scripts.phone_physics.assets import simulator

    OUT.mkdir(exist_ok=True)
    geometry = read(HERE / "mass_properties.json")
    with (ROOT / SQUASH).open() as f:
        classes = {r["class_name"]: r for r in csv.DictReader(f)}
    heldout = {r["id"] for r in read(ROOT / "docs/dataset_phone15_split.json")["test"]}
    observations = interactions["objects"]
    by_id = {r["dataset_id"]: r for r in observations.values()}
    table = []
    for o in data["objects"]:
        i = o["id"]
        p = o["parameters"]
        phone = by_id.get(i)
        g = geometry[i]
        if g["input"] not in o["asset_paths"].values() or g.get("tet_input") != o.get(
            "tetrahedral_candidate_path"
        ):
            raise ValueError(f"{i} 几何路径与质量积分记录不一致")
        # Only the release overlay may be checked out without the LFS base.
        for key, digest in (("input", "sha256"), ("tet_input", "tet_sha256")):
            if key not in g:
                continue
            mesh = ROOT / data["root_path"] / g[key]
            if not mesh.is_file():
                mesh = ROOT / g[key]
            if (
                mesh.is_file()
                and hashlib.sha256(mesh.read_bytes()).hexdigest() != g[digest]
            ):
                raise ValueError(
                    f"{i} 几何已变化，需重新运行 mass_properties.py 并重建清单"
                )
        mass = value(p, "mass_g") / 1000
        vol = g["volume_m3"]
        rho = mass / vol
        notes = [REVIEW[i]] if i in REVIEW else []
        # Preserve each previous field (with units and provenance) for exact rollback.
        changed = {}
        if not math.isclose(value(p, "density_kg_m3") or 0, rho, rel_tol=1e-5):
            changed["density_kg_m3"] = p["density_kg_m3"]
            p["density_kg_m3"] = {
                "value": rho,
                "kind": "mass_over_model_volume",
                "unit": "kg/m3",
                "source": str(REL / "mass_properties.json"),
                "note": "质量除以所选几何体积。用于当前模型，非基材密度。",
            }
        slide = contact(i, p, observations, phone, heldout)
        if phone and phone["press"]:
            press = phone["press"]
            E = phone["selected"]["E_Pa"] / 1000
            if not math.isclose(E, value(p, "young_modulus_kPa")):
                if (
                    not press.get("use_fit")
                    or not press["fit_mae_mm"] < press["previous_mae_mm"]
                ):
                    raise ValueError(i)
                changed["young_modulus_kPa"] = p["young_modulus_kPa"]
                p["young_modulus_kPa"] = {
                    "value": E,
                    "kind": "low_load_press",
                    "source": CONTACTS,
                    "unit": "kPa",
                    "note": "低载按压等效模量，按留出轮误差选择。",
                }
        options = {"mass_kg": mass, "friction": slide["value"], "model": "rigid"}
        elastic = None
        if o["representation"] == "deformable_candidate":
            E = value(p, "young_modulus_kPa") * 1000
            nu = value(p, "poisson_ratio")
            if phone and (
                not math.isclose(E, phone["selected"]["E_Pa"])
                or nu != phone["selected"]["nu"]
            ):
                raise ValueError(i)
            options.update(model="fem", E_Pa=E, nu=nu)
            elastic = {
                "E_Pa": E,
                "nu": nu,
                "E_kind": p["young_modulus_kPa"]["kind"],
                "nu_kind": "assumed",
                "nu_interval": p["poisson_ratio"].get("assumed_range"),
            }
            if phone:
                pr = phone["press"]
                summary = pr.get("summary", {})
                elastic.update(
                    load_N=pr.get("load_N", summary.get("E_load_range_N")),
                    selected_by_press=pr.get("use_fit", True),
                    fit_holdout_mae_mm=pr.get(
                        "fit_mae_mm", summary.get("E_test_mae_mm")
                    ),
                    baseline_holdout_mae_mm=pr.get(
                        "previous_mae_mm", summary.get("prior_test_mae_mm")
                    ),
                )
        check = None
        if i in PRODUCE:
            c = classes[PRODUCE[i]]
            lo, mean, hi = [
                float(c[k])
                for k in (
                    "apparent_density_p05_kg_m3",
                    "apparent_density_kg_m3",
                    "apparent_density_p95_kg_m3",
                )
            ]
            scale = (rho / mean) ** (1 / 3)
            check = {
                "source": SQUASH,
                "category": c["class_name"],
                "density_p05_mean_p95": [lo, mean, hi],
                "size_ratio_if_mean_density": scale,
            }
            if phone and abs(scale - 1) > 0.1:
                notes.append(
                    f"按同类平均密度推算，线性尺寸约为当前的 {scale:.2f} 倍。仅提示复测，未自动缩放。"
                )
            if not phone:
                elastic.update(
                    E_class_p05_p95_Pa=[
                        1000 * float(c[k]) for k in ["E_p05_kPa", "E_p95_kPa"]
                    ]
                )
        if i == "056_tennis_ball":
            check = {
                "source": "https://www.physics.sydney.edu.au/~cross/PUBLICATIONS/31.%20Spin.pdf",
                "inertia_factor": 0.55,
            }
        settings = simulator(options, vol, shell=i == "new_13")
        if "tet_volume_m3" in g:
            settings["tetrahedral_genesis"] = simulator(
                options, g["tet_volume_m3"], shell=i == "new_13"
            )
        # The rigid and FEM densities may belong to different geometries.
        settings["identification"] = {
            "id": i,
            "body_geometry": g["input"],
            "volume_m3": vol,
            "volume_basis": g["volume_basis"],
            "distribution": g["distribution"],
            "center_of_mass_m": g["com_m"],
            "inertia_at_com_kg_m2": [
                [x * mass for x in row] for row in g["inertia_per_kg_m2"]
            ],
            "tetrahedra": g.get("tet_input"),
            "contact_index": slide,
            "static_friction": None,
            "table_friction": None,
            "elastic": elastic,
            "damage_N": value(p, "damage_force_N"),
            "damage_kind": p["damage_force_N"]["kind"],
            "damage_measured": False,
            "check": check,
            "review": notes,
        }
        source = OUT / (i + ".json")
        save(source, settings)
        path = str(source.relative_to(ROOT))
        p["simulation_friction"] = {
            "value": slide["value"],
            "kind": slide["kind"],
            "source": path,
            "unit": "1",
            "note": "用于手指滑动的仿真输入，依据见 identification.contact_index。",
        }
        if phone:
            o["source_notes"] = o.get("notes", [])
            o["notes"] = [*notes, *phone.get("review", [])]
            if phone["press"]:
                o["notes"].append(
                    "E 取按压筛选结果或复核后保留的初值。泊松比取假设值。"
                )
            o["notes"].append(
                "食指滑动选用值见 simulation_friction。未验证静摩擦与桌面摩擦。"
            )
            o["notes"] = list(dict.fromkeys(o["notes"]))
        if changed:
            o["previous_parameters"] = changed
        paths = o["asset_paths"]
        if "genesis" in paths:
            paths["source_genesis"] = paths["genesis"]
        paths["genesis"] = path
        if phone:
            phone["package_paths"]["genesis"] = path
            if "tet_input" in g:
                phone["package_paths"]["tetrahedra_settings"] = path
                phone["tetrahedra_settings_key"] = "tetrahedral_genesis"
        o["simulation_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        table.append(
            {
                "id": i,
                "name": o["name"],
                "source": "phone" if phone else "simulation",
                "model": options["model"],
                "x_mm": value(p, "bbox_mm")[0],
                "y_mm": value(p, "bbox_mm")[1],
                "z_mm": value(p, "bbox_mm")[2],
                "mass_g": value(p, "mass_g"),
                "mass_kind": p["mass_g"]["kind"],
                "density_kg_m3": rho,
                "volume_basis": g["volume_basis"],
                "tet_density_kg_m3": settings.get("tetrahedral_genesis", {}).get(
                    "density_kg_m3"
                ),
                "mu_reference": value(p, "reference_friction"),
                "mu_used": slide["value"],
                "mu_kind": slide["kind"],
                "E_Pa": options.get("E_Pa"),
                "E_kind": (elastic or {}).get("E_kind"),
                "nu_assumed": options.get("nu"),
                "damage_low_N": value(p, "damage_force_N")[0],
                "damage_high_N": value(p, "damage_force_N")[1],
                "damage_kind": p["damage_force_N"]["kind"],
                "review": " ".join(notes),
                "settings": path,
            }
        )
    with (HERE / "simulation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {
                k: float(f"{v:.10g}") if isinstance(v, float) else v
                for k, v in row.items()
            }
            for row in table
        )
    data["simulation_review"] = {
        "settings": "asset_paths.genesis",
        "geometry": str(REL / "mass_properties.json"),
        "table": str(REL / "simulation.csv"),
        "notes": "原始导出保留在 source_genesis。使用已有四面体时读 tetrahedral_genesis。惯量与质心在物理输入坐标系内。形变材料和损伤仍待验证。",
    }
