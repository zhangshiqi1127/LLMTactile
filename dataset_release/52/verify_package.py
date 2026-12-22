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

from build import BASE, DOC, HERE, NEW, ROOT, ROWS, digest, read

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
    assert read(paths["genesis"]) == p["genesis"] == obj["genesis_source_settings"]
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
    for entry in m["phone_integration"]["asset_files"]:
        value = archive.read(entry["path"])
        assert (
            len(value) == entry["size_bytes"]
            and hashlib.sha256(value).hexdigest() == entry["sha256"]
        ), entry["path"]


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
    assert {i for i in previous if previous[i] != current[i]} == ROWS.keys() - {NEW}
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
        "PASS 52 件，27 件手机重建，7 替换、1 新增，原始划分不变。8 个 GLB、网格、质量、3 份四面体和 52 个预览均通过校验。",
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
            if o["id"] in ROWS
            for k in o["asset_paths"].values()
        )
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
                "请从 dataset_release/52/index.html 浏览本轮重建。当前清单为 dataset_release/52/manifest.json。根目录旧说明仅用于追溯原资产。\n",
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
