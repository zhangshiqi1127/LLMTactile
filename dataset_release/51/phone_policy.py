"""Project the phone source records onto the simulation classes, keeping source assets intact."""

from pathlib import Path


def apply_phone_policy(data, soft_ids):
    """Apply the phone policy to active entries, preserving nested historical records."""
    soft_ids = set(soft_ids)
    seen = set()
    for obj in data["objects"]:
        if not obj.get("source_package"):
            continue
        sid = "ph_" + Path(obj["source_package"]).name.lower()
        seen.add(sid)
        if sid in soft_ids:
            if obj["representation"] != "deformable_candidate":
                raise ValueError(f"{sid} 缺少原始软体记录")
            continue
        if obj["representation"] == "rigid_candidate":
            continue
        if obj["representation"] != "deformable_candidate":
            raise ValueError(f"{sid} 类型未知")
        obj["representation"] = "rigid_candidate"
        obj["parameters"]["young_modulus_kPa"] = None
        obj["parameters"]["poisson_ratio"] = None
        obj["tetrahedral_candidate_path"] = None
        obj["asset_paths"].pop("tetrahedra_npz", None)
        geo = obj["geometry_source_record"]
        geo.pop("tetrahedra_npz", None)
        geo.pop("tetrahedra_sha256", None)
        obj["notes"].insert(
            0, "项目按刚体仿真。原始配置和采集备注中的弹性参数与四面体仅供追溯。"
        )
    extra = set(data["phone_integration"].get("unsplit_ids", []))
    present = {o["id"] for o in data["objects"] if o.get("source_package")}
    if len(seen) != 15 + len(extra) or not extra <= present or not soft_ids <= seen:
        raise ValueError("手机物体清单与指定软体不一致")
    data["deformable_count"] = sum(
        o["representation"] == "deformable_candidate" for o in data["objects"]
    )
    data["phone_integration"]["simulation_policy"] = {
        "source": "risk_mvp/frontend/phone15.py#PHONE19_SOFT_IDS",
        "soft_ids": sorted(soft_ids),
        "note": "手机资产仅列表中的物体按软体分类，其余按刚体。源文件、原始四面体检查和旧版本记录保留。",
    }


def apply_contacts(manifest, interactions, damage):
    """Publish the selected contact parameters without replacing the historical priors."""
    if "damage_review" not in manifest:
        raise ValueError("仅在确认清单写入接触设置")
    rows = {v["dataset_id"]: v for v in interactions["objects"].values()}
    ids = {o["id"] for o in manifest["objects"] if o.get("source_package")}
    if len(rows) != 19 or ids != set(rows) or not damage["objects"].keys() <= ids:
        raise ValueError("复核物体与清单不一致")
    for o in manifest["objects"]:
        key = o["id"]
        if key not in rows:
            continue
        row = rows[key]
        p = o["parameters"]
        if (
            o["asset_paths"]["path"] != row["glb"]
            or row["reference_friction"] != p["reference_friction"]["value"]
            or row["mass_g"] != round(p["mass_g"]["value"], 5)
        ):
            raise ValueError(f"{key} 实物或先验与复核记录不一致")
        slide = row["sliding"]
        p["xhand_contact_friction"] = None
        if slide["adopt"]:
            mu = slide["mu_k_candidate"]
            if not mu > 0 or mu != row["selected"]["friction"]:
                raise ValueError(f"{key} 选用摩擦与拟合结果不一致")
            p["xhand_contact_friction"] = {
                "value": mu,
                "kind": "index_sliding_candidate",
                "source": "dataset_release/51/interaction_candidates.json",
                "evidence": slide["evidence"],
                "trial": slide["evidence"] in ("two", "intermittent"),
                "note": slide.get(
                    "review", "XHand 食指滑动候选，未标定静摩擦、桌面和其他手指。"
                ),
            }
        if key in damage["objects"]:
            event = damage["objects"][key]
            lo, hi = event["range_N"]
            if row["name"] != event["name"] or not 0 < lo < hi:
                raise ValueError(f"{key} 损伤复核标注无效")
            p["damage_force_N"] = {
                "value": [lo, hi],
                "criterion": p["damage_force_N"]["criterion"],
                "kind": "simulation_sensitivity_setting",
                "source": "dataset_release/51/phone_damage.json",
                "note": event["observation"]
                + " 依抓取反馈下调仿真范围，未实测永久损伤力。",
                "enabled": True,
                "scope": "phone15 --damage",
            }
    manifest["status"] = (
        "51 个离线候选。19 件手机实物含食指滑动复核，2 件更新仿真损伤范围。原训练划分不变。"
    )
    manifest["phone_integration"]["friction_note"] = (
        "reference_friction 保留原先验。xhand_contact_friction 提供采用的食指滑动候选，空值沿用先验。默认训练仍随机化。"
    )
    manifest["damage_review"]["note"] = (
        "单片薯片和蛋糕纸托采用复核后的仿真范围。其余保留原先的经验区间，均非损伤力实测。"
    )


def apply_damage_ranking(ranking, manifest, damage):
    active = {o["id"]: o for o in manifest["objects"]}
    changed = set(manifest["phone_integration"]["unsplit_ids"]) | set(damage["objects"])
    for r in ranking["objects"]:
        if r["id"] in changed:
            entry = active[r["id"]]["parameters"]["damage_force_N"]
            r["damage_force_N"] = entry
            r["midpoint_N"] = sum(entry["value"]) / 2
    ranking["objects"].sort(key=lambda r: r["midpoint_N"])
    ranking["status"] = "experience_candidates_with_phone_simulation_settings"
