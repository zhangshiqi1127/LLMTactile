"""Check published paths, content, benchmark membership and optional portable export."""

import argparse
import base64
import hashlib
import math
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from build import BASE, BOWL, DOC, HERE, NEW, ROOT, ROWS, digest, read

GALLERY = ROOT / "docs_progress/img/dataset_52"
LEGACY = BASE / "dataset_51_assets_parameters_v1.zip"


def check_mesh(obj):
    import numpy as np
    import trimesh

    paths = {k: ROOT / v for k, v in obj["asset_paths"].items()}
    p = read(paths["physics"])
    n = p["name"]
    assert digest(paths["object"]) == p["metadata_sha256"]
    assert digest(paths["path"]) == p["visual_sha256"]
    assert digest(paths["closed_surface_ply"]) == p["mesh"]["sha256"]
    assert (
        read(paths["source_genesis"]) == p["genesis"] == obj["genesis_source_settings"]
    )
    mass = p["measured_mass_kg"]
    m = trimesh.load(paths["closed_surface_ply"], process=False)
    assert m.is_volume and math.isclose(
        m.volume * p["density_kg_m3"], mass, rel_tol=1e-5
    )
    visual = trimesh.load(paths["path"], force="mesh", process=False)
    assert np.allclose(visual.extents[[0, 2, 1]], m.extents, atol=1e-6)
    assert visual.visual.material.baseColorTexture is not None
    assert "map_Kd skin.png" in paths["material"].read_text()
    assert (
        paths["textured_obj"].read_text().split("mtllib ")[1].splitlines()[0]
        == paths["material"].name
    )
    folder = HERE / "views" / n
    wrapped = (folder / "model.js").read_text().split('"')
    assert (
        wrapped[1] == n and base64.b64decode(wrapped[3]) == paths["path"].read_bytes()
    )
    for f in ["preview", "comparison", "photos"]:
        assert (folder / (f + ".jpg")).is_file()
    if not p["press"]:
        assert "tetrahedra_npz" not in paths
        return
    audit = read(paths["tetrahedra_audit"])
    assert audit["sha256"] == digest(paths["tetrahedra_npz"])
    assert digest(paths["path"].with_name(audit["source"])) == audit["source_sha256"]
    cfg = read(ROOT / obj["geometry_source_record"]["tetrahedra_settings"])
    with np.load(paths["tetrahedra_npz"], allow_pickle=False) as tet:
        v, t = tet["vertices_m"], tet["tetrahedra"]
        assert t.min() >= 0 and t.max() < len(v)
        pts = v[t]
        volume = np.linalg.det(pts[:, 1:] - pts[:, :1]) / 6
        assert volume.min() > 0 and len(volume) == audit["tetrahedra"]
        assert math.isclose(
            volume.sum() * cfg["fem_material"]["rho"], mass, rel_tol=1e-4
        )
    assert (
        cfg["fem_material"]["E"] == p["selected"]["E_Pa"]
        and cfg["fem_material"]["nu"] == p["selected"]["nu"]
    )
    assert p["press"]["summary"]["E_test_mae_mm"] is not None


def check_paths(m, archive):
    files = set(archive.namelist())
    for x in m["objects"]:
        for v in x["asset_paths"].values():
            if isinstance(v, str):
                assert v in files or m["root_path"] + "/" + v in files, (x["id"], v)
    for item in read(HERE / "mass_properties.json").values():
        for key, sha in [("input", "sha256"), ("tet_input", "tet_sha256")]:
            if key not in item:
                continue
            raw = item[key]
            snapshot = m["root_path"] + "/" + raw
            assert (
                hashlib.sha256(
                    archive.read(snapshot if snapshot in files else raw)
                ).hexdigest()
                == item[sha]
            ), raw
    for entry in m["phone_integration"]["asset_files"]:
        value = archive.read(entry["path"])
        assert (
            len(value) == entry["size_bytes"]
            and hashlib.sha256(value).hexdigest() == entry["sha256"]
        ), entry["path"]


def check_profiles(data, contacts):
    import copy
    import csv

    import calibration as cal
    import evidence as ev
    import mujoco
    import numpy as np

    obs = ev.read(ev.OBS)
    laws = read(HERE / "corotated.json")
    assert set(laws) == {
        s
        for s, v in obs["press"].items()
        if "unit_curve_mm_N_per_MPa" in v.get("fit", {})
    }
    geometry = read(HERE / "mass_properties.json")
    heldout = {r["id"] for r in read(ROOT / "docs/dataset_phone15_split.json")["test"]}
    by_id = {r["dataset_id"]: r for r in contacts["objects"].values()}
    sid_by_id = {r["dataset_id"]: sid for sid, r in contacts["objects"].items()}
    assert obs["sliding"].keys() == contacts["objects"].keys()
    assert len(obs["press"]) == 14
    with (HERE / "simulation.csv").open(encoding="utf-8-sig") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert len(rows) == len(geometry) == 52
    restored = {}
    for o in data["objects"]:
        i = o["id"]
        paths = o["asset_paths"]
        file = ROOT / paths["genesis"]
        assert digest(file) == o["simulation_sha256"]
        cfg = read(file)
        p = o["parameters"]
        g = geometry[i]
        info = cfg["identification"]
        assert i == info["id"] and g["input"] in paths.values()
        assert (
            info["body_geometry"] == g["input"]
            and info["center_of_mass_m"] == g["com_m"]
        )
        assert rows[i]["settings"] == paths["genesis"]
        assert np.linalg.eigvalsh(info["inertia_at_com_kg_m2"]).min() > 0
        mass = p["mass_g"]["value"] * 0.001
        np.testing.assert_allclose(
            info["inertia_at_com_kg_m2"],
            np.array(g["inertia_per_kg_m2"]) * mass,
            atol=1e-14,
        )
        assert math.isclose(cfg["mass_kg"], mass)
        assert math.isclose(
            float(rows[i]["density_kg_m3"]), cfg["density_kg_m3"], rel_tol=1e-8
        )
        assert math.isclose(cfg["density_kg_m3"] * g["volume_m3"], mass, rel_tol=1e-7)
        assert math.isclose(
            p["density_kg_m3"]["value"], cfg["density_kg_m3"], rel_tol=1e-5
        )
        applied = info.get("simulation_friction", info["contact_index"])
        mu = applied["value"]
        assert applied["kind"] == rows[i]["mu_kind"]
        assert math.isclose(float(rows[i]["mu_used"]), mu, rel_tol=1e-8)
        assert (
            p["simulation_friction"]["value"]
            == cfg["rigid_hand_friction"]
            == cfg["rigid_material"]["friction"]
            == mu
        )
        assert info["table_friction"] is None and info["static_friction"] is None
        assert info["damage_N"] == p["damage_force_N"]["value"]
        review = info["damage_review"]
        assert (
            review["range_N"]
            == info["damage_N"]
            == [float(rows[i]["damage_low_N"]), float(rows[i]["damage_high_N"])]
        )
        assert (
            not review["measured"] and 0 < review["range_N"][0] < review["range_N"][1]
        )
        assert (
            review["criterion"]
            == rows[i]["damage_criterion"]
            == p["damage_force_N"]["criterion"]
        )
        if i in by_id:
            r = by_id[i]
            sid = sid_by_id[i]
            assert r["selected"]["friction"] == info["contact_index"]["value"]
            assert bool(rows[i]["mu_reference"]) == (
                r["reference_friction"] is not None
            )
            trial = ev.friction_trials(info["contact_index"], obs["sliding"][sid])
            stored = info["contact_index"]["trials"]
            assert trial["per_record"] == stored["per_record"]
            if "selected" in trial:
                for k, v in trial["selected"].items():
                    assert v == stored["selected"][k]
            if sid in obs["press"]:
                record = obs["press"][sid]
                trace = ev.press_trace(record)
                if height := cal.height_record(record):
                    trace["plane_check"] = height
                assert info["press_trace"] == trace
            if "contact_review" in r:
                assert (
                    r["contact_review"]
                    == cal.slide_review(obs["sliding"][sid])
                    == info["contact_index"]["contact_review"]
                )
            if info["elastic"]:
                if "unit_curve_mm_N_per_MPa" in record["fit"]:
                    assert laws[sid]["mesh_sha256"] == g["sha256"]
                    check = cal.law_review(
                        record["fit"], laws[sid], r["selected"]["E_Pa"]
                    )
                    assert check == info["elastic"]["corotated_check"]
                selected = r["press_selection"]
                result = ev.material_analysis(
                    obs["press"][sid]["fit"],
                    selected["original_Pa"],
                    r["press"].get("fit_status") == "history_dependent",
                )
                assert result["adopt"] == selected["adopt"]
                assert np.allclose(
                    result["candidate_check_mae_mm"], selected["candidate_check_mae_mm"]
                )
                assert math.isclose(
                    r["selected"]["E_Pa"],
                    result["candidate_Pa"]
                    if result["adopt"]
                    else result["original_Pa"],
                )
            assert r["package_paths"]["genesis"] == paths["genesis"]
        for donor, val in info["contact_index"].get("donors", {}).items():
            assert donor not in heldout
            assert contacts["objects"][donor]["selected"]["friction"] == val
        if "tet_input" in g:
            tet = cfg["tetrahedral_genesis"]
            fem = tet["fem_material"]
            assert math.isclose(fem["rho"] * g["tet_volume_m3"], mass)
            assert math.isclose(fem["E"] * 0.001, p["young_modulus_kPa"]["value"])
            mat = info["elastic"]
            assert mat["nu"] == fem["nu"] and mat["E_Pa"] == fem["E"]
            assert math.isclose(mat["shear_Pa"] * 2 * (1 + mat["nu"]), fem["E"])
            assert math.isclose(mat["bulk_Pa"] * 3 * (1 - 2 * mat["nu"]), fem["E"])
            if (source := mat.get("nu_transfer")) and source["hold_reduced"]:
                assert math.isclose(
                    mat["E_Pa"] / (1 - mat["nu"] ** 2),
                    source["original_E_Pa"] / (1 - source["original_nu"] ** 2),
                )
            assert fem["nu"] == p["poisson_ratio"]["value"] and 0 <= fem["nu"] < 0.5
            assert math.isclose(
                (fem["friction_mu"] * tet["hand_coup_friction"]) ** 0.5, mu
            )
            if i in by_id:
                assert (
                    by_id[i]["package_paths"]["tetrahedra_settings"] == paths["genesis"]
                )
                assert by_id[i]["tetrahedra_settings_key"] == "tetrahedral_genesis"
                assert math.isclose(fem["E"], by_id[i]["selected"]["E_Pa"])
        else:
            assert (
                cfg["model"] == "rigid"
                and not p["young_modulus_kPa"]
                and not p["poisson_ratio"]
            )
        item = copy.deepcopy(o)
        item.pop("simulation_sha256")
        item["parameters"].pop("simulation_friction")
        if "source_notes" in item:
            item["notes"] = item.pop("source_notes")
        item["asset_paths"].pop("genesis")
        if "source_genesis" in item["asset_paths"]:
            item["asset_paths"]["genesis"] = item["asset_paths"].pop("source_genesis")
        item["parameters"].update(item.pop("previous_parameters", {}))
        restored[i] = item
    model = mujoco.MjModel.from_xml_path(str(HERE / "bowl/plastic_bowl.xml"))
    assert np.isclose(model.body_mass[1], 0.15, rtol=1e-4)
    assert np.allclose(model.mat_rgba[0], [0.12, 0.62, 0.63, 1])
    return restored


def validate():
    if not __debug__:
        raise RuntimeError("请关闭 Python -O 后校验")
    data = read(HERE / "manifest.json")
    assert data == read(ROOT / DOC)
    current = {o["id"]: o for o in data["objects"]}
    previous = {o["id"]: o for o in read(BASE / "manifest.json")["objects"]}
    assert len(current) == len(data["objects"]) == data[
        "object_count"
    ] == 52 and current.keys() == previous.keys() | {NEW}
    restored = check_profiles(data, read(HERE / "interaction_candidates.json"))
    assert {i for i in previous if previous[i] != restored[i]} == (
        ROWS.keys() - {NEW}
    ) | {BOWL}
    assert (
        sum(o["representation"] == "deformable_candidate" for o in current.values())
        == data["deformable_count"]
        == 21
    )
    rank = read(HERE / "damage-ranking.json")["objects"]
    assert len(rank) == 52 and {r["id"]: r["damage_force_N"] for r in rank} == {
        i: o["parameters"]["damage_force_N"] for i, o in current.items()
    }
    contacts = read(HERE / "interaction_candidates.json")
    assert digest(HERE / "manifest.json") == contacts["manifest_sha256"]
    assert len(contacts["objects"]) == 27
    for sid, r in contacts["objects"].items():
        obj = current[r["dataset_id"]]
        p = obj["parameters"]
        assert r["glb"] == obj["asset_paths"]["path"]
        assert r["damage_force_N"] == p["damage_force_N"]["value"]
        assert math.isclose(r["selected"]["mass_kg"] * 1000, p["mass_g"]["value"])
        assert (
            r["selected"]["friction"]
            == (p["xhand_contact_friction"] or p["reference_friction"])["value"]
        )
        assert (sid in data["phone_integration"]["simulation_policy"]["soft_ids"]) == (
            obj["representation"] == "deformable_candidate"
        )
    sys.path.insert(0, str(ROOT))
    from risk_mvp.frontend import phone15

    original = phone15.phone_objects(phone15.PHONE19_MANIFEST)
    all_rows = phone15.phone_objects(HERE / "manifest.json", include_unsplit=True)
    active = phone15.phone_objects(
        HERE / "manifest.json", include_unsplit=True, asset_damage=True
    )
    assert {k: v["damage_N"] for k, v in active.items()} == {
        k: v["damage_force_N"] for k, v in contacts["objects"].items()
    }
    assert len(original) == 15 and original == phone15.phone_objects(
        HERE / "manifest.json"
    )
    assert len(all_rows) == 27 and set(all_rows) == contacts["objects"].keys()
    assert phone15.deformable_ids(all_rows) == set(
        data["phone_integration"]["simulation_policy"]["soft_ids"]
    )
    assert len(data["phone_integration"]["unsplit_ids"]) == 12
    for ident, (n, label) in ROWS.items():
        obj = current[ident]
        assert (
            obj["name"] == label and all_rows["ph_" + n.lower()]["dataset_id"] == ident
        )
        if ident != NEW:
            assert obj["replaced_baseline"]["previous_record"] == previous[ident]
        check_mesh(obj)
    gallery = read(GALLERY / "manifest.json")["objects"]
    assert len(gallery) == 52 and {x["id"] for x in gallery} == current.keys()
    for r in gallery:
        assert (GALLERY / r["image"]).is_file() and r["visual_source"] == current[
            r["id"]
        ]["asset_paths"]["path"]
    for entry in data["phone_integration"]["asset_files"]:
        f = ROOT / entry["path"]
        if f.is_relative_to(HERE):
            assert f.is_file() and digest(f) == entry["sha256"], f
    print(
        "PASS 52 件，27 件手机重建，7 替换、1 新增，原始划分不变。52 份物理配置、21 套四面体质量、彩色碗和 52 个预览均通过校验。",
        flush=True,
    )
    return data


def export(data, target):
    target = target.resolve()
    checksum = target.with_suffix(".sha256")
    if target.suffix != ".zip" or target.exists() or checksum.exists():
        raise ValueError("请指定未使用的 ZIP 文件名")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        result = Path(temp) / "dataset.zip"
        subprocess.run(
            [sys.executable, str(BASE / "verify_package.py"), "--export", str(result)],
            check=True,
        )
        files = {
            ROOT / DOC,
            ROOT / "docs/squash_class_properties_v1.csv",
            HERE / "simulation.csv",
            ROOT / "docs/dataset_48_contact_friction_mapping_v1.json",
            BASE / "phone_damage.json",
            HERE / "observations.json",
            HERE / "damage_evidence.json",
            HERE / "compression_sources.json",
            HERE / "corotated.json",
            HERE / "evidence.html",
            HERE / "mass_properties.json",
            ROOT / "docs_progress/index.html",
            GALLERY / "manifest.json",
            ROOT / "docs/dataset_phone15_split.json",
        }
        files.update(
            (GALLERY / x["image"]).resolve()
            for x in read(GALLERY / "manifest.json")["objects"]
        )
        files.update(
            ROOT / k
            for o in data["objects"]
            if o["id"] in ROWS or o["id"] == BOWL
            for k in o["asset_paths"].values()
        )
        files.update(ROOT / o["asset_paths"]["genesis"] for o in data["objects"])
        for file in (
            "README.md",
            "manifest.json",
            "damage-ranking.json",
            "parameters.csv",
            "parameters.json",
            "index.html",
            "summary.json",
            "texture_review.json",
            "textures.html",
            "interaction_candidates.json",
        ):
            files.add(HERE / file)
        for n, _ in ROWS.values():
            files.update(
                HERE / "views" / n / k
                for k in ["model.js", "comparison.jpg", "photos.jpg", "preview.jpg"]
            )
        with zipfile.ZipFile(result, "a", compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(files):
                s = f.relative_to(ROOT).as_posix()
                if s in z.namelist():
                    assert f.read_bytes() == z.read(s), s
                else:
                    z.write(f, s)
            z.writestr(
                "START_HERE.txt",
                "从 dataset_release/52/evidence.html 查看 52 件参数依据，从 dataset_release/52/index.html 浏览本轮重建。当前清单为 dataset_release/52/manifest.json。根目录旧说明仅用于追溯原资产。\n",
            )
        with zipfile.ZipFile(result) as z:
            assert z.testzip() is None
            assert len(set(z.namelist())) == len(z.namelist())
            check_paths(data, z)
            for f in files:
                assert z.read(f.relative_to(ROOT).as_posix()) == f.read_bytes()
        with result.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        shutil.move(result, target)
        checksum.write_text(f"{sha}  {target.name}\n")
        print("PASS ZIP 校验与资产路径", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    manifest = validate()
    if args.export:
        export(manifest, args.export)
    else:
        subprocess.run([sys.executable, str(BASE / "verify_package.py")], check=True)
