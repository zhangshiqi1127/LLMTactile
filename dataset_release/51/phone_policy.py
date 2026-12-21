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
        obj["notes"].insert(0, "项目按刚体仿真。原始配置和采集备注中的弹性参数与四面体仅供追溯。")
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
