"""Assemble verified material and geometry outputs, preserving the frozen 51 snapshot."""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "51"
REL = HERE.relative_to(ROOT)
DOC = Path("docs/dataset_52_confirmed_v1.json")
sys.path.insert(0, str(BASE))
import phone_updates as legacy

ROWS = {
    "012_strawberry": ("Strawberry", "草莓"),
    "new_05": ("pear", "梨"),
    "new_09": ("Biscuit_carton", "饼干纸盒"),
    "new_13": ("thin_plastic_cup", "薄塑料杯"),
    "new_27": ("Cupcake", "纸杯蛋糕"),
    "new_28": ("Stuffed_toy", "香蕉毛绒玩具"),
    "ext_007_empty_can": ("Aluminum_beverage_can", "铝饮料罐（含内容物）"),
    "phone_spray_bottle": ("Spray_bottle", "喷雾瓶"),
}
NEW = "phone_spray_bottle"
BOWL = "ext_008_plastic_bowl"
read, write = legacy.read, legacy.write


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tets(folder, name):
    import numpy as np
    import tetgen
    import trimesh

    proxy = (folder / "press_proxy.ply").exists()
    src = folder / ("press_proxy.ply" if proxy else f"{name}_surface.ply")
    cfg = folder / ("proxy_genesis.json" if proxy else "genesis.json")
    settings = read(cfg)
    mesh = trimesh.load(src, process=False)
    if not mesh.is_volume:
        raise ValueError(src)
    switches = "pq1.3/7YQa" + format(mesh.volume / 500, ".14f") if proxy else "pQ"
    v, t, *_ = tetgen.TetGen(
        np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32)
    ).tetrahedralize(switches=switches)
    e = v[t]
    vol = (
        np.einsum(
            "ij,ij->i",
            np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]),
            e[:, 3] - e[:, 0],
        )
        / 6
    )
    ratio = vol.sum() / mesh.volume
    mass = vol.sum() * settings["density_kg_m3"] * 1000
    if not (
        vol.min() > 0
        and abs(ratio - 1) < 1e-3
        and abs(mass - settings["mass_kg"] * 1000) < 0.01
    ):
        raise ValueError((src, vol.min(), ratio, mass))
    dst = folder / "candidate_tets.npz"
    np.savez_compressed(dst, vertices_m=v, tetrahedra=t)
    audit = {
        "status": "pass_static_mesh_checks",
        "sha256": digest(dst),
        "source": src.name,
        "source_sha256": digest(src),
        "settings": cfg.name,
        "tetrahedra": len(t),
        "vertices": len(v),
        "tetgen_switches": switches,
        "tet_volume_m3": float(vol.sum()),
        "volume_ratio": float(ratio),
        "implied_mass_g": float(mass),
        "min_volume_m3": float(vol.min()),
    }
    write(folder / "candidate_tets_audit.json", audit)
    print(name, len(t), mass, "g", flush=True)


def collect(batch, physical):
    import trimesh

    summary = read(batch / "summary.json")
    results = {x["name"]: x for x in summary["results"]}
    data = read(physical / "estimates.json")["objects"]
    if (
        summary["failed"]
        or len(data) != 8
        or set(results) != {x[0] for x in ROWS.values()}
        or {o["name"] for o in data} != set(results)
    ):
        raise ValueError("需要完整的八件重建和对应辨识结果")
    for o in data:
        n = o["name"]
        row = results[n]
        src = batch.parent / o["version"] / "asset"
        dest = HERE / "phone_mesh" / n
        obj = ROOT / "phone_captures" / n / "object.json"
        info = read(src / "info.json")
        if (
            row["id"] != o["version"]
            or info["geometry"] != row["mesh"]
            or not row["mesh"]["watertight"]
            or row["mesh"]["self_intersecting_faces"]
        ):
            raise ValueError(n)
        if (
            digest(obj) != o["metadata_sha256"]
            or digest(src / f"{n}.glb") != o["visual_sha256"]
            or digest(src / f"{n}_surface.ply") != o["mesh"]["sha256"]
        ):
            raise ValueError(n + " 版本与辨识输入不符")
        dest.mkdir(parents=True, exist_ok=True)
        for key in (
            "path",
            "textured_obj",
            "material",
            "texture",
            "closed_surface_ply",
        ):
            f = legacy.files(n)[key]
            shutil.copyfile(src / f, dest / f)
        if (src / "normal.png").exists():
            shutil.copyfile(src / "normal.png", dest / "normal.png")
        shutil.copyfile(obj, dest / "object.json")
        meta = read(obj)
        info.update(
            mass_g=meta["mass_g"],
            geometry_notes=row["notes"],
            reconstruction_id=row["id"],
        )
        write(dest / "info.json", info)
        o["mesh"]["file"] = f"{n}_surface.ply"
        o.update(
            estimated={**o["selected"], "density_kg_m3": o["density_kg_m3"]},
            measured_mass_kg=meta["mass_g"] / 1000,
            body_type=meta["body_type"],
            geometry=o["mesh"],
            warnings=o["review"],
        )
        write(dest / "physics.json", o)
        write(dest / "genesis.json", o["genesis"])
        mesh = trimesh.load(dest / o["mesh"]["file"], process=False)
        if not mesh.is_volume:
            raise ValueError(n)
        mesh.export(dest / "surface.obj", digits=11, include_normals=False)
        if o["press"]:
            if (physical / n / "press_proxy.ply").is_file():
                for f in ("press_proxy.ply", "proxy_genesis.json"):
                    shutil.copyfile(physical / n / f, dest / f)
            tets(dest, n)
        print(n, row["id"], flush=True)
    for f in ("parameters.csv", "parameters.json"):
        (HERE / f).write_text((physical / f).read_text())
    for f in ("textures.html", "texture_review.json", "summary.json"):
        shutil.copyfile(batch / f, HERE / f)

    from size_review import calibrate

    calibrate(HERE)


def assemble():
    # Reuse the released schema, with the earlier manifest kept as provenance.
    legacy.ASSETS = REL / "phone_mesh"
    legacy.BASE = "dataset_release/51/manifest.json"
    data = read(BASE / "manifest.json")
    meta = data["phone_integration"]
    origin = {o["id"]: o for o in data["objects"]}
    interactions = read(BASE / "interaction_candidates.json")
    if NEW in origin or not (ROWS.keys() - {NEW}) <= origin.keys():
        raise ValueError("ID 映射有误")
    for ident, (n, label) in ROWS.items():
        folder = legacy.ASSETS / n
        p = read(ROOT / folder / "physics.json")
        s = p["selected"]
        sid = "ph_" + n.lower()
        if ident == NEW:
            prior = {
                "id": ident,
                "name": label,
                "group": "坚固物体",
                "parameters": {
                    "reference_friction": {
                        "value": s["friction"],
                        "kind": "index_sliding_candidate",
                        "source": str(folder / "physics.json"),
                        "note": "无旧仿真值，取本次食指滑动估计。",
                    },
                    "damage_force_N": {
                        "value": [15, 40],
                        "kind": "simulation_category_prior",
                        "source": "risk_mvp/objects.py#CATEGORIES.sturdy",
                        "note": "沿用坚固物体类别的仿真区间，未实测。",
                        "criterion": "仿真占位",
                    },
                },
            }
        else:
            prior = origin[ident]
        o = legacy.updated_record(prior, n)
        o["name"] = label
        paths = o["asset_paths"]
        par = o["parameters"]
        if ident == NEW:
            del o["replaced_baseline"]
            o.update(selection_status="新增手机实物，未分配训练或测试")
            par.update(prior["parameters"])
        else:
            meta["replacement_folders"][ident] = n
        evidence = "repeated" if p["mu_repeated"] else "single_trial"
        inherited = p.get("transferred_from")
        if inherited:
            evidence = "previous_specimen"
        par["xhand_contact_friction"] = {
            "value": s["friction"],
            "kind": "index_sliding_candidate",
            "unit": "1",
            "source": paths["physics"],
            "evidence": evidence,
            "note": (f"沿用 {inherited}。" if inherited else "")
            + "食指与物体的动摩擦候选值，不能代替桌面或静摩擦。",
        }
        o["notes"].append(par["damage_force_N"]["note"])
        for k, f in [
            ("normal", "normal.png"),
            ("press_proxy", "press_proxy.ply"),
            ("proxy_genesis", "proxy_genesis.json"),
        ]:
            if (ROOT / folder / f).is_file():
                paths[k] = str(folder / f)
        if p["press"]:
            par["poisson_ratio"].update(
                note="假设区间中点，未独立辨识。", assumed_range=p["press"]["nu_range"]
            )
            meta["simulation_policy"]["soft_ids"].append(sid)
            audit = read(ROOT / paths["tetrahedra_audit"])
            meta["tetrahedra_results"][n] = audit
            o["geometry_source_record"]["tetrahedra_settings"] = str(
                folder / audit["settings"]
            )
            if "press_proxy" in paths:
                o["notes"].append(
                    "四面体来自实体代理，配套 proxy_genesis.json 的密度与原网格不同。"
                )
        origin[ident] = o
        for key in sorted(paths.values()):
            f = ROOT / key
            meta["asset_files"].append(
                {"path": key, "size_bytes": f.stat().st_size, "sha256": digest(f)}
            )
        interactions["objects"][sid] = {
            "name": n,
            "label": label,
            "dataset_id": ident,
            "glb": paths["path"],
            "package_paths": {
                "visual": paths["path"],
                "surface": paths["closed_surface_ply"],
                "tetrahedra": paths.get("tetrahedra_npz"),
                "genesis": paths["genesis"],
                "tetrahedra_settings": o["geometry_source_record"].get(
                    "tetrahedra_settings"
                ),
            },
            "mass_g": par["mass_g"]["value"],
            "density_kg_m3": p["density_kg_m3"],
            "bbox_mm": par["bbox_mm"]["value"],
            "damage_force_N": par["damage_force_N"]["value"],
            "damage_source": par["damage_force_N"]["kind"],
            "deformation_limit_pct": None,
            "reference_friction": par["reference_friction"]["value"]
            if ident != NEW
            else None,
            "friction_source": "paired_candidate"
            if p["mu_repeated"]
            else "single_trial",
            "sliding": {
                **p["sliding"],
                "adopt": True,
                "mu_k_candidate": s["friction"],
                "evidence": evidence,
            },
            "press": p["press"],
            "selected": s,
            "review": p["review"],
        }
    bowl = origin[BOWL]
    bowl["original_asset_paths"] = bowl["asset_paths"]
    bowl["asset_paths"] = {
        k: str(REL / "bowl" / f)
        for k, f in {
            "path": "plastic_bowl.xml",
            "visual_obj": "plastic_bowl_visual.obj",
            "material": "material.mtl",
            "license": "LICENSE",
        }.items()
    }
    record = bowl["geometry_source_record"]
    record.update(
        path=bowl["asset_paths"]["path"], visual_obj=bowl["asset_paths"]["visual_obj"]
    )
    record["appearance"].update(
        rgba=[0.12, 0.62, 0.63, 1],
        description="青绿色塑料为展示选色。保留源模型几何、质量和碰撞形状。",
    )
    bowl["visual_preview_path"] = bowl["asset_paths"]["visual_obj"]
    data["objects"] = list(origin.values())
    data.update(
        version=DOC.stem,
        created_local_date="2026-12-23",
        status="52 件候选，27 件手机实物。12 训、3 测固定。新增批次未验证整手回放。",
        object_count=len(origin),
        deformable_count=sum(
            x["representation"] == "deformable_candidate" for x in origin.values()
        ),
        baseline_manifest=legacy.BASE,
    )
    for key in ("issues", "selected_adaptation_ids", "excluded_unresolved"):
        data[key] = [
            x
            for x in data[key]
            if (x.get("object", x.get("id")) if isinstance(x, dict) else x) not in ROWS
        ]
    data["damage_review"] = {
        "source": str(REL / "damage-ranking.json"),
        "note": "均为仿真情景。按物体查看 damage_evidence.json 及逐件配置的 damage_review。原 15 件基准默认使用历史范围。",
    }
    meta.update(
        phone_count=27,
        replacement_count=18,
        added_count=9,
        unsplit_ids=sorted(set(meta["unsplit_ids"]) | ROWS.keys()),
        source_zip="dataset_release/51/dataset_51_assets_parameters_v1.zip",
        source_note="原版归档与前 4 件替换在 dataset_release/51，本轮 8 件在 dataset_release/52/phone_mesh。具体路径见 asset_paths。",
        friction_note="食指滑动选用值见 interaction_candidates.json，参考值保留原来源。未辨识静摩擦和桌面摩擦。",
        native_check_note="原 15 件有无接触短时重力检查，其余 12 件仅静态检查。",
    )
    policy = meta["simulation_policy"]
    policy.update(
        soft_ids=sorted(policy["soft_ids"]),
        source="risk_mvp/frontend/phone15.py#PHONE27_SOFT_IDS",
    )
    meta["user_decisions"].update(
        Aluminum_beverage_can="含内容物饮料罐替换空罐，保留旧 ID",
        Stuffed_toy="香蕉毛绒玩具替换毛绒兔",
        Spray_bottle="仅喷雾瓶新增 ID",
    )

    interactions["press_batches"].append("1222_press_index")
    interactions["press_episodes"] += 3
    interactions["slide_episodes"] += 8
    interactions["notes"].append(
        "新增批次以食指方向配对，玩具仅一组暂用。模型均为候选值，原始拟合见各 physics.json。路径以仓库根目录为准。"
    )
    for sid, x in interactions["objects"].items():
        if x["dataset_id"] not in ROWS:
            paths = origin[x["dataset_id"]]["asset_paths"]
            x["package_paths"] = {
                "visual": paths["path"],
                "surface": paths.get("closed_surface_ply"),
                "tetrahedra": paths.get("tetrahedra_npz"),
                "genesis": paths.get("genesis"),
            }
    from profiles import adapt

    adapt(data, interactions)
    write(HERE / "manifest.json", data)
    shutil.copyfile(HERE / "manifest.json", ROOT / DOC)
    interactions.update(version=8, manifest_sha256=digest(HERE / "manifest.json"))
    write(HERE / "interaction_candidates.json", interactions)
    rank = read(BASE / "damage-ranking.json")
    entries = []
    for i, x in enumerate(origin.values()):
        damage = x["parameters"]["damage_force_N"]
        entries.append(
            {
                "id": x["id"],
                "name": x["name"],
                "damage_force_N": damage,
                "new_candidate": bool(x.get("source_package")),
                "midpoint_N": sum(damage["value"]) / 2,
                "baseline_index": i,
            }
        )
    rank.update(
        status="simulation_scenarios_with_contact_evidence",
        count=len(entries),
        dataset=str(DOC),
        objects=sorted(entries, key=lambda row: row["midpoint_N"]),
    )
    write(HERE / "damage-ranking.json", rank)
    print(data["object_count"], data["deformable_count"], len(interactions["objects"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=Path)
    ap.add_argument("--physics", type=Path)
    args = ap.parse_args()
    if args.mesh and args.physics:
        collect(args.mesh, args.physics)
    elif args.mesh or args.physics:
        ap.error("请同时提供外观与参数目录")
    assemble()
