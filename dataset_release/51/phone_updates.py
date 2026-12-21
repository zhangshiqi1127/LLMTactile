"""Publish measured phone meshes while preserving the archived phone15 release."""

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path("dataset_release/51/phone_mesh")
BASE = "docs/dataset_43_genesis_repaired_v1.json"
# teacup is the ceramic cup. new_23 is a different, metal mug.
REPLACE = {
    "teacup": "Mug",
    "new_21": "Shampoo_bottle",
    "new_15": "icecream_cone",
    "new_31": "tofu",
}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def files(name):
    return {
        "path": f"{name}.glb",
        "surface_obj": "surface.obj",
        "closed_surface_ply": f"{name}_surface.ply",
        "textured_obj": f"{name}.obj",
        "material": f"{name}.mtl",
        "texture": "skin.png",
        "physics": "physics.json",
        "genesis": "genesis.json",
        "object": "object.json",
        "info": "info.json",
    }


def publish(batch):
    """Build the four tracked bundles from verified local outputs, without recording raw captures."""
    sys.path.insert(0, str(ROOT))
    from scripts.phone_physics.assets import geometry, positive, simulator

    baseline = {o["id"]: o for o in read(ROOT / BASE)["objects"]}
    summary = read(batch / "summary.json")
    results = {r["name"]: r for r in summary["results"]}
    if (
        summary["failed"]
        or len(results) != len(REPLACE)
        or results.keys() != set(REPLACE.values())
    ):
        raise ValueError("需要包含四个目标物体的完整重建批次")
    for ident, name in REPLACE.items():
        item = results[name]
        src = batch.parent / item["id"]
        dest = ROOT / ASSETS / name
        obj = read(ROOT / "phone_captures" / name / "object.json")
        mass = positive(obj["mass_g"], "mass_g")
        if obj["body_type"] != "rigid" or obj["name"] != name:
            raise ValueError(f"{name} 需要已标注的刚体数据")
        info = read(src / "asset/info.json")
        geom, mesh = geometry(name, src)
        if (
            info["geometry"] != item["mesh"]
            or info["geometry"]["self_intersecting_faces"]
        ):
            raise ValueError(f"{name} 几何检查与汇总不符")
        for d, value in info["dimensions"].items():
            if obj.get(d) is not None and abs(obj[d] - value) > 0.01:
                raise ValueError(f"{name} 的 {d} 已修改，请重新定标")
        geom["file"] = files(name)["closed_surface_ply"]
        mu = baseline[ident]["parameters"]["reference_friction"]["value"]
        params = {"model": "rigid", "mass_kg": mass / 1000, "friction": mu}
        genesis = simulator(params, geom["volume_m3"])
        params["density_kg_m3"] = genesis["density_kg_m3"]
        warnings = ["参考摩擦沿用旧对象的候选值，未做新实物与指腹的配对标定。"]
        if name == "Mug":
            warnings.append(
                "杯壁和底厚为几何估计。等效密度对厚度敏感，不能用作陶瓷材料密度。"
            )
        if name == "tofu":
            warnings.append("称重与近似尺寸推算的等效密度偏高，需复核尺寸及封闭体积。")
        physics = {
            "name": name,
            "estimated": params,
            "measured_mass_kg": params["mass_kg"],
            "body_type": "rigid",
            "geometry": geom,
            "genesis": genesis,
            "warnings": warnings,
            "sources": {
                "model": "project_phone_policy",
                "mass_kg": "object.json",
                "friction": "legacy_reference_unvalidated",
                "density_kg_m3": "mass_over_closed_mesh_volume",
            },
        }
        dest.mkdir(parents=True, exist_ok=True)
        for key in (
            "path",
            "textured_obj",
            "material",
            "texture",
            "closed_surface_ply",
        ):
            f = files(name)[key]
            (dest / f).write_bytes((src / "asset" / f).read_bytes())
        # Keep all welded vertices and faces, independent of UV seams. No hull approximation.
        mesh.export(dest / "surface.obj", digits=11, include_normals=False)
        info.update(
            mass_g=mass, reconstruction_id=item["id"], geometry_notes=item["notes"]
        )
        for key, record in (
            ("object", obj),
            ("info", info),
            ("physics", physics),
            ("genesis", genesis),
        ):
            write(dest / files(name)[key], record)


def updated_record(previous, name):
    folder = ASSETS / name
    paths = {k: (folder / v).as_posix() for k, v in files(name).items()}
    obj, info, p = [read(ROOT / paths[k]) for k in ("object", "info", "physics")]
    if (
        obj["name"] != name
        or obj["body_type"] != "rigid"
        or p["measured_mass_kg"] != obj["mass_g"] / 1000
    ):
        raise ValueError(f"{name} 质量或类型与配置不一致")
    geom = dict(
        path=paths["path"],
        surface_obj=paths["surface_obj"],
        closed_surface_ply=paths["closed_surface_ply"],
        bbox_mm=info["xyz_mm"],
        source=paths["object"],
        status="phone_reconstruction_static_checks_only",
        visual_frame="GLB +Y up",
        physics_frame="OBJ/PLY +Z up",
        unit="m",
        volume_cm3=p["geometry"]["volume_m3"] * 1e6,
        **info["geometry"],
    )

    def field(value, kind, key, unit, note):
        return {
            "value": value,
            "kind": kind,
            "source": paths[key],
            "unit": unit,
            "note": note,
        }

    par = {
        "bbox_mm": field(
            info["xyz_mm"],
            "reconstructed_bbox_from_partly_estimated_annotation",
            "info",
            "mm",
            info["geometry_notes"],
        ),
        "mass_g": field(
            obj["mass_g"],
            "real_measured_mass",
            "object",
            "g",
            "用户提供的本件实物称重。",
        ),
        "density_kg_m3": field(
            p["estimated"]["density_kg_m3"],
            "measured_mass_over_reconstructed_volume",
            "physics",
            "kg/m3",
            "称重质量除以封闭网格体积，供刚体仿真使用。",
        ),
        "xhand_contact_friction": None,
        "young_modulus_kPa": None,
        "poisson_ratio": None,
    }
    for key in ("reference_friction", "damage_force_N"):
        par[key] = copy.deepcopy(previous["parameters"][key])
        par[key]["transfer_status"] = (
            "legacy_range_transferred_unvalidated_for_new_instance"
        )
        par[key]["note"] += " 新实物沿用该候选值，尚未针对本件实物验证。"
    return {
        "id": previous["id"],
        "name": previous["name"],
        "group": previous["group"],
        "representation": "rigid_candidate",
        "geometry_source": paths["object"],
        "geometry_source_record": geom,
        "asset_paths": paths,
        "visual_preview_path": paths["path"],
        "tetrahedral_candidate_path": None,
        "parameters": par,
        "source_package": folder.as_posix(),
        "genesis_source_settings": p["genesis"],
        "integration_status": "unsplit_static_mesh_checks_only",
        "selection_status": "手机重建实物，替换同一 ID 的历史资产",
        "notes": [
            info["geometry_notes"],
            *p["warnings"],
            "仅完成静态网格校验，未验证接触与损伤。",
        ],
        "replaced_baseline": {
            "id": previous["id"],
            "name": previous["name"],
            "baseline_manifest": BASE,
            "previous_record": previous,
        },
    }


def apply_updates(data):
    """Same transformation for the LFS snapshot, new builds, and already updated manifests."""
    meta = data["phone_integration"]
    hashes = [
        x for x in meta["asset_files"] if not Path(x["path"]).is_relative_to(ASSETS)
    ]
    for i, o in enumerate(data["objects"]):
        if o["id"] not in REPLACE:
            continue
        name = REPLACE[o["id"]]
        old = (
            o["replaced_baseline"]["previous_record"] if o.get("source_package") else o
        )
        entry = updated_record(old, name)
        data["objects"][i] = entry
        for key in sorted(entry["asset_paths"].values()):
            path = ROOT / key
            hashes.append(
                {
                    "path": key,
                    "size_bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    phone = [o for o in data["objects"] if o.get("source_package")]
    if len(phone) != 19 or sum("replaced_baseline" in o for o in phone) != 11:
        raise ValueError("手机资产数或替换数不一致")
    meta.update(
        asset_files=hashes,
        replacement_count=11,
        phone_count=len(phone),
        unsplit_ids=sorted(REPLACE),
        replacement_folders=REPLACE,
        source_note="原采集包提供 15 件。另 4 件位于 dataset_release/51/phone_mesh，未分配训练或测试。",
        friction_note="原 15 件使用视觉先验，本次 4 件保留历史参考摩擦，均未在本清单中标为指腹实测。",
        native_check_note="仅原 15 件有无接触短时重力检查。其余 4 件只做网格与资产加载检查。",
    )
    data["deformable_count"] = sum(
        o["representation"] == "deformable_candidate" for o in data["objects"]
    )
    data["status"] = (
        "51 个离线候选，11 个替换、8 个新增。原 15 件手机实物划分保持不变，另 4 件未分组。接触和损伤待验证。"
    )
    if "damage_review" in data:
        data["status"] += " 损伤力区间沿用用户确认的候选值。"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    publish(parser.parse_args().batch)
    for kind in ("phone_reconstruction", "confirmed"):
        path = ROOT / f"docs/dataset_51_{kind}_v1.json"
        data = read(path)
        apply_updates(data)
        write(path, data)
        if kind == "confirmed":
            write(ROOT / "dataset_release/51/manifest.json", data)
        else:
            local = ROOT / data["phone_integration"]["asset_copy"]
            if local.exists():
                write(local / "dataset_manifest.json", data)
    active = {o["id"]: o for o in data["objects"]}
    ranking = read(ROOT / "docs/dataset_51_damage_confirmed_v1.json")
    for row in ranking["objects"]:
        if row["id"] in REPLACE:
            row["damage_force_N"] = active[row["id"]]["parameters"]["damage_force_N"]
    for target in (
        "docs/dataset_51_damage_confirmed_v1.json",
        "dataset_release/51/damage-ranking.json",
    ):
        write(ROOT / target, ranking)
