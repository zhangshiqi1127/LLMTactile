"""Resolve measured and nominal values into consistent per-geometry simulation inputs."""

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import calibration as cal
import evidence as ev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = HERE.relative_to(ROOT)
OUT = HERE / "simulation"
SQUASH = "docs/squash_class_properties_v1.csv"
SQUASH_FRICTION = {"new_05", "new_03", "018_plum"}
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
    obs = ev.read(ev.OBS)
    laws = read(HERE / "corotated.json")
    priors = {
        i: row
        for row in read(HERE / "compression_sources.json").values()
        for i in row["ids"]
    }
    reviews = ev.read(ev.REVIEW_FILE)
    events = ev.read("dataset_release/51/phone_damage.json")["objects"]
    hand_map = {x["id"]: x["effective_mu"] for x in ev.read(ev.MAPPING)["objects"]}
    sid_by_id = {r["dataset_id"]: s for s, r in observations.items()}
    mapping = data["phone_integration"]["simulation_policy"]
    mapping["benchmark_damage_N"] = {}
    interactions["notes"].append(
        "以 selected 和逐件仿真配置为当前值。press 保留原始拟合。press_selection 记录指端参考敏感性与第三轮筛选。"
    )
    if set(obs["sliding"]) != set(observations):
        raise ValueError("采集记录与交互清单不匹配")
    # Settle measured sources before any analogous material. Order must not affect transfer.
    for key, record in observations.items():
        if record["friction_source"] not in ("paired_candidate", "single_trial"):
            continue
        check = cal.slide_review(obs["sliding"][key])
        if not check or not math.isclose(
            check["raw_mu"], record["selected"]["friction"], rel_tol=1e-6
        ):
            raise ValueError(f"{key} 原始摩擦与滑动记录不匹配")
        if check["adopt"]:
            record["selected"]["friction"] = check["paired_median_mu"]
        record["contact_review"] = check
    interactions["notes"].append(
        "sliding 保留原始读数。contact_review 交叉检查方向和行程，采用值见 selected。两种估计来自同组数据。"
    )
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
        if phone and phone["sliding"]["evidence"] == "previous_specimen":
            notes.append("食指滑动记录和损伤范围来自上一个样品。本件只更新外观、尺寸与称重。")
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
        sid = sid_by_id.get(i)
        if i.startswith("bread_") or i == "new_30":
            slide = {
                "value": hand_map[i],
                "kind": "hand_prior",
                "source": ev.MAPPING,
                "previous": slide["value"],
                "note": "按项目手指接触先验替代异源引擎预设。未实测。",
            }
        if i == "new_14":
            donor = observations["ph_icecream_cone"]
            if (
                donor["friction_source"] != "paired_candidate"
                or "ph_icecream_cone" in heldout
            ):
                raise ValueError("脆筒来源不足")
            mu = donor["selected"]["friction"]
            slide = {
                "value": mu,
                "kind": "surface_analogy",
                "source": CONTACTS,
                "family": "干脆烘焙表面",
                "donors": {"ph_icecream_cone": mu},
                "note": "仅一个相近物，保留低可信度。",
            }
        if phone:
            if check := phone.get("contact_review"):
                slide["contact_review"] = check
                if check["adopt"]:
                    changed["xhand_contact_friction"] = p["xhand_contact_friction"]
                    p["xhand_contact_friction"] = {
                        **p["xhand_contact_friction"],
                        "kind": "paired_direction_travel",
                        "value": slide["value"],
                        "source": CONTACTS,
                        "note": "方向与行程双方法逐组复核。仅限同种食指滑动。",
                    }
                    notes.append("采用两种配对方法的组中位数，单组留出只检查重复性。")
                elif (
                    check["xy_checked"] > 0
                    and check["opposing_xy_count"] * 2 < check["xy_checked"]
                ):
                    notes.append(
                        "多数往返在传感器平面上没有清晰反向。斜向受力可能影响估计。"
                    )
            if slide["evidence"] == "previous_specimen":
                slide["kind"] = "previous_specimen"
            slide["trials"] = ev.friction_trials(slide, obs["sliding"][sid])
            stats = slide["trials"].get("selected") or {}
            if "group_loo_mae" in stats and phone["reference_friction"] is not None:
                stats["reference_mae"] = statistics.mean(
                    abs(t["mu"] - phone["reference_friction"])
                    for t in obs["sliding"][sid]
                )
            # A one-pass sample or a proxy is not a repeatability interval.
            if slide["kind"] != "paired_candidate":
                slide["observed_range"] = None
        if slide.get("donors"):
            slide["donor_groups_span"] = ev.span(
                [x["mu"] for source in slide["donors"] for x in obs["sliding"][source]]
            )
        record = obs["press"].get(sid)
        trace = ev.press_trace(record) if record else None
        if trace:
            height = cal.height_record(record)
            if height:
                trace["plane_check"] = height
                if (height["range_mm"] or 0) > 5:
                    notes.append(
                        "同一载荷下接触高度变化超过 5 mm。检查滚动、落点与残余形变。"
                    )
        damage = ev.damage_review(i, p, reviews, events, trace)
        if phone and i not in data["phone_integration"]["unsplit_ids"]:
            mapping["benchmark_damage_N"][sid] = damage["original_N"]
        final = damage["basis"] == "user_final"
        if final or damage["range_N"] != damage["original_N"]:
            kind = "user_final" if final else "literature_scenario"
            changed["damage_force_N"] = p["damage_force_N"]
            p["damage_force_N"] = {
                "value": damage["range_N"],
                "source": ev.REVIEW_FILE,
                "kind": kind,
                "note": damage["notes"],
                "criterion": damage["criterion"],
                "enabled": False,
            }
            if phone:
                phone.update(
                    damage_force_N=damage["range_N"],
                    damage_source=kind,
                )
            notes.append(damage["notes"])
        elif damage["criterion"] != p["damage_force_N"]["criterion"]:
            changed["damage_force_N"] = p["damage_force_N"]
            p["damage_force_N"] = {
                **changed["damage_force_N"],
                "criterion": damage["criterion"],
                "note": damage["notes"],
                "review_source": ev.REVIEW_FILE,
            }
        robust = None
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
            f = record["fit"]
            if f["nu_assumed"] != phone["selected"]["nu"] or not math.isclose(
                f["source_E_Pa"],
                press.get("fitted_Pa") or press["summary"]["E_candidate_Pa"],
            ):
                raise ValueError(i)
            robust = ev.material_analysis(
                f,
                phone["selected"]["E_Pa"],
                press.get("fit_status") == "history_dependent",
            )
            if robust["adopt"]:
                changed.setdefault("young_modulus_kPa", p["young_modulus_kPa"])
                p["young_modulus_kPa"] = {
                    "value": robust["candidate_Pa"] / 1000,
                    "source": ev.OBS,
                    "unit": "kPa",
                    "kind": "bounded_press",
                    "note": "两种指端行程假设下，第三轮预测误差均降低。",
                }
                phone["selected"]["E_Pa"] = robust["candidate_Pa"]
                notes.append(p["young_modulus_kPa"]["note"])
            phone["press_selection"] = robust
        # 保留 contact_index 的原始滑动证据，仿真单独采用同类果蔬参考值。
        friction = slide
        if i in SQUASH_FRICTION:
            category = PRODUCE[i]
            friction = {
                "value": round(float(classes[category]["mu_amontons"]), 3),
                "kind": "Squash_class_GelSight",
                "category": category,
                "source": SQUASH,
            }
        options = {"mass_kg": mass, "friction": friction["value"], "model": "rigid"}
        elastic = None
        if o["representation"] == "deformable_candidate":
            transfer = {}
            if i in priors:
                if phone:
                    raise ValueError("同类先验不能替换手机实物标定")
                cal.transfer_material(p, changed, priors[i], transfer)
                notes.append(priors[i]["note"])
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
                **transfer,
                "nu_kind": "class_compression_proxy" if transfer else "assumed",
                "bulk_Pa": E / (3 * (1 - 2 * nu)),
                "shear_Pa": E / (2 * (1 + nu)),
                "nu_interval": p["poisson_ratio"].get("assumed_range"),
            }
            if phone:
                if "unit_curve_mm_N_per_MPa" in f:
                    if laws[sid]["mesh_sha256"] != g["sha256"]:
                        raise ValueError("按压网格已变更，需要重新计算压入模板")
                    law = cal.law_review(f, laws[sid], E)
                    elastic["corotated_check"] = law
                    if not law["full"]:
                        notes.append(
                            f"共旋压入模板仅解到约 {law['max_solved_N']:.2f} N，未覆盖完整拟合段。"
                        )
                pr = phone["press"]
                summary = pr.get("summary", {})
                elastic.update(
                    reference_check=robust,
                    load_N=pr.get("load_N", summary.get("E_load_range_N")),
                    selected_by_press=pr.get("use_fit", True),
                    baseline_holdout_mae_mm=pr.get(
                        "previous_mae_mm", summary.get("prior_test_mae_mm")
                    ),
                )
                elastic["selected_check_mae_mm"] = robust[
                    "candidate_check_mae_mm"
                    if robust["adopt"]
                    else "original_check_mae_mm"
                ][1]
                elastic["fit_holdout_mae_mm"] = elastic["selected_check_mae_mm"]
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
                        1000
                        * float(c[k])
                        * transfer.get("nu_transfer", {}).get("E_scale", 1.0)
                        for k in ["E_p05_kPa", "E_p95_kPa"]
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
            "press_trace": trace,
            "damage_review": damage,
            "damage_N": value(p, "damage_force_N"),
            "damage_kind": p["damage_force_N"]["kind"],
            "damage_measured": False,
            "check": check,
            "review": notes,
        }
        if i in SQUASH_FRICTION:
            settings["identification"]["simulation_friction"] = friction
        source = OUT / (i + ".json")
        save(source, settings)
        path = str(source.relative_to(ROOT))
        p["simulation_friction"] = {
            "value": friction["value"],
            "kind": friction["kind"],
            "source": path,
            "unit": "1",
            "note": "仿真采用 Squash 同类果蔬参考值，原接触依据保留在 identification.contact_index。"
            if i in SQUASH_FRICTION
            else "用于手指滑动的仿真输入，依据见 identification.contact_index。",
        }
        if phone:
            o["source_notes"] = o.get("notes", [])
            o["notes"] = [*notes, *phone.get("review", [])]
            if phone["press"]:
                o["notes"].append(
                    "E 取按压筛选结果或复核后保留的初值。泊松比取假设值。"
                )
            o["notes"].append(
                p["simulation_friction"]["note"]
                if i in SQUASH_FRICTION
                else "食指滑动选用值见 simulation_friction。未验证静摩擦与桌面摩擦。"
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
        contact_check = slide.get("contact_review", {})
        law = (elastic or {}).get("corotated_check", {})
        pressure = (trace or {}).get("plane_check", {})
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
                "mu_reference": phone["reference_friction"]
                if phone
                else value(p, "reference_friction"),
                "mu_used": friction["value"],
                "mu_kind": friction["kind"],
                "mu_group_median": contact_check.get("raw_mu"),
                "mu_crosscheck_groups": contact_check.get("common_groups"),
                "mu_crosscheck_adopt": contact_check.get("adopt"),
                "mu_lag_minus1": contact_check.get("lag_medians", [None, None])[0],
                "mu_lag_plus1": contact_check.get("lag_medians", [None, None])[1],
                "mu_group_count": slide.get("trials", {}).get("selected", {}).get("n"),
                "mu_group_loo_mae": slide.get("trials", {})
                .get("selected", {})
                .get("group_loo_mae"),
                "mu_reference_mae": slide.get("trials", {})
                .get("selected", {})
                .get("reference_mae"),
                "press_1_to_3_N_per_mm": (trace or {}).get("secant_1_to_3_N_mm"),
                "E_Pa": options.get("E_Pa"),
                "E_kind": (elastic or {}).get("E_kind"),
                "E_sensitivity_low_Pa": robust["sensitivity_Pa"][0] if robust else None,
                "E_sensitivity_high_Pa": robust["sensitivity_Pa"][1]
                if robust
                else None,
                "E_selected_check_mae_mm": (elastic or {}).get("selected_check_mae_mm"),
                "nu_assumed": options.get("nu"),
                "nu_kind": (elastic or {}).get("nu_kind"),
                "bulk_Pa": (elastic or {}).get("bulk_Pa"),
                "shear_Pa": (elastic or {}).get("shear_Pa"),
                "height_span_at_1p5N_mm": pressure.get("range_mm"),
                "corotated_max_solved_N": law.get("max_solved_N"),
                "corotated_full_support": law.get("full"),
                "corotated_check_max_N": law.get("load_N", [None])[-1],
                "corotated_mae_mm": law.get("mae_mm"),
                "damage_low_N": value(p, "damage_force_N")[0],
                "damage_high_N": value(p, "damage_force_N")[1],
                "damage_kind": p["damage_force_N"]["kind"],
                "damage_basis": damage["basis"],
                "damage_criterion": damage["criterion"],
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
        "profile_version": 4,
        "compression_sources": str(REL / "compression_sources.json"),
        "corotated_templates": str(REL / "corotated.json"),
        "observations": ev.OBS,
        "damage": ev.REVIEW_FILE,
        "settings": "asset_paths.genesis",
        "geometry": str(REL / "mass_properties.json"),
        "table": str(REL / "simulation.csv"),
        "notes": "原始导出保留在 source_genesis。使用已有四面体时读 tetrahedral_genesis。惯量与质心在物理输入坐标系内。形变材料和损伤仍待验证。",
    }
    sync_batch(interactions)


def sync_batch(interactions):
    """Refresh the current summary, keeping phone_mesh/*/physics.json as the raw fit."""
    summary = read(HERE / "parameters.json")
    for row in summary["objects"]:
        phone = interactions["objects"]["ph_" + row["name"].lower()]
        row["mu_index"] = phone["selected"]["friction"]
        selection = phone.get("press_selection")
        if not selection:
            continue
        row["E_Pa"] = phone["selected"]["E_Pa"]
        row["E_test_mae_mm"] = selection[
            "candidate_check_mae_mm" if selection["adopt"] else "original_check_mae_mm"
        ][1]
        if selection["adopt"]:
            row["E_status"] = "bounded_press"
            row["review"] = "。".join(
                phone["review"] + ["已采用双情景拟合。参考物剔除范围对应原始拟合。"]
            )
    save(HERE / "parameters.json", summary)
    with (HERE / "parameters.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=summary["objects"][0], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(summary["objects"])
