"""目录和文件一致性检查，不推进仿真。"""

import base64
import csv
import hashlib
import importlib
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = json.loads((HERE / "manifest.json").read_text())
DATA = MANIFEST["objects"]
NEW = [x for x in DATA if x.get("new")]


def test_restore_sources():
    restore = importlib.import_module("dataset_release.100.restore")
    legacy = restore.legacy_files(DATA)
    assert len(legacy) == 210
    assert len([r for r in DATA if restore.legacy_files([r])]) == 39
    assert len([r for r in NEW if r["dataset"] == "Squash"]) == 5
    for r in NEW:
        if r["dataset"] != "Squash":
            restore.check_files(HERE / "assets" / r["id"], r)


def test_restore_legacy_is_selective(tmp_path, monkeypatch):
    restore = importlib.import_module("dataset_release.100.restore")
    archive = tmp_path / "legacy.zip"
    monkeypatch.setattr(restore, "BASE", archive)
    monkeypatch.setattr(restore, "ROOT", tmp_path)
    name = "risk_mvp/assets/model.obj"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name, b"x" * 2048)
        z.writestr("old.json", b"obsolete")
    checksum = archive.with_suffix(".sha256")
    checksum.write_text("0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        restore.restore_legacy([name])
    assert not (tmp_path / name).exists()
    checksum.write_text(restore.digest(archive))
    restore.restore_legacy([name])
    assert (tmp_path / name).read_bytes() == b"x" * 2048
    assert not (tmp_path / "old.json").exists()
    (tmp_path / name).write_bytes(b"local")
    restore.restore_legacy([name])
    assert (tmp_path / name).read_bytes() == b"local"


def test_ids_and_baselines():
    assert (
        len(DATA)
        == len({r["id"].casefold() for r in DATA})
        == len({r["name"] for r in DATA})
        == MANIFEST["object_count"] == 101
    )
    assert sum(r["source"] == "phone" for r in DATA) == MANIFEST["phone"] == 61
    assert len(NEW) == 15
    assert sum(r["model"] == "fem" for r in NEW) == 5
    assert {r["id"] for r in NEW} == set(
        json.loads((HERE / "sources.json").read_text())
    )
    with (ROOT / MANIFEST["parameter_table"]).open(encoding="utf-8-sig") as f:
        assert [r["id"] for r in csv.DictReader(f)] == [r["id"] for r in DATA]
    with (HERE.parent / "52/simulation.csv").open(encoding="utf-8-sig") as f:
        prev = {r["id"]: r for r in csv.DictReader(f)}
    assert len(prev) == 52
    for r in DATA[:52]:
        for k in ("mu_used", "mass_g", "damage_low_N", "damage_high_N"):
            assert float(prev[r["id"]][k]) == r[k]
    assert "Strawberry" not in [r["id"] for r in DATA]
    assert {p.stem for p in (HERE / "simulation").glob("*.json")} == {
        r["id"] for r in NEW
    }


def test_benchmark_unchanged():
    path = ROOT / MANIFEST["benchmark_table"]
    assert path == HERE / "simulation.csv"
    with path.open(encoding="utf-8-sig") as f:
        frozen = list(csv.DictReader(f))
    with (ROOT / MANIFEST["parameter_table"]).open(encoding="utf-8-sig") as f:
        full = list(csv.DictReader(f))
    assert len(frozen) == 100
    assert [{k: r[k] for k in frozen[0]} for r in full[:100]] == frozen
    assert [r["id"] for r in full[100:]] == MANIFEST["outside_benchmark"] == ["egg_tart_mold"]
    for size in (98, 99, 100):
        meta = json.loads((ROOT / f"docs/dataset_{size}_split.json").read_text())
        assert meta["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_egg_tart_mold():
    import trimesh

    row = DATA[-1]
    assert row["id"] == "egg_tart_mold" and row["model"] == "rigid"
    files = {k: ROOT / v for k, v in row["assets"].items()}
    cfg = json.loads(files["genesis"].read_text())
    assert json.loads(files["physics"].read_text())["genesis"] == cfg
    mesh = trimesh.load(files["ply"], process=False)
    assert mesh.is_volume and np.allclose(mesh.extents * 1000, [73, 73, 18])
    assert row["mass_g"] == 0.41
    assert row["density_kg_m3"] * mesh.volume == pytest.approx(cfg["mass_kg"])
    assert cfg["mass_kg"] == pytest.approx(row["mass_g"] / 1000)
    slide = json.loads(files["sliding"].read_text())
    assert slide["dataset"] == "1231_friction"
    assert slide["results"][0]["fit"]["mu"] == cfg["rigid_hand_friction"] == row["mu_used"]
    damage = json.loads(files["damage"].read_text())
    assert damage["dataset"] == "1231_press_index"
    assert damage["range_N"] == cfg["identification"]["damage_force_N"] == [0.1, 0.45]
    assert damage["recommended_N"] == row["damage_recommended_N"] == 0.20
    assert row["damage_basis"] == "press_onset_proxy"
    restore = importlib.import_module("dataset_release.100.restore")
    restore.check_files(HERE / "assets" / row["id"], row)


def test_egg_friction_source():
    row = next(r for r in DATA if r["id"] == "egg")
    folder = HERE.parent / "phone_1225"
    config = json.loads((ROOT / row["settings"]).read_text())
    physics = json.loads((folder / "egg/physics.json").read_text())
    scenario = json.loads((folder / "sources.json").read_text())["items"]["egg"]["simulation_friction"]
    assert config == physics["genesis"]
    assert config["identification"]["simulation_friction"] == scenario
    assert row["mu_kind"] == scenario["kind"] == "literature_static_upper"
    assert row["mu_used"] == scenario["mu"] == physics["selected"]["friction"] == 0.28
    assert config["rigid_hand_friction"] == config["rigid_material"]["friction"] == 0.28
    env = config["environment_kwargs"]
    assert env["cube_friction"] == env["robot_friction"] == 0.28
    measured = config["identification"]["contact_index"]
    assert measured["kind"] == "index_sliding" and measured["quality"] == "weak"
    assert measured["mu"] == pytest.approx(0.1151635311)


def test_progress_catalog():
    """检查进度页实际嵌入的两份列表，避免只更新总数或图册链接。"""
    import xml.etree.ElementTree as ET

    from PIL import Image

    progress = ROOT / "docs_progress"
    page = (progress / "index.html").read_text(encoding="utf-8")

    def block(key):
        text = page.split(f"<!-- assets-{key}-start -->")[1].split(
            f"<!-- assets-{key}-end -->"
        )[0]
        return ET.fromstring(f"<root>{text}</root>")

    cards = block("gallery").findall(".//figure")
    rows = block("table").findall("tr")
    assert len(cards) == len(rows) == len(DATA)
    by_id = {c.attrib["data-id"]: c for c in cards}
    settings = {c.attrib["data-id"]: c for c in rows}
    assert by_id.keys() == settings.keys() == {r["id"] for r in DATA}
    assert len({card.find(".//img").attrib["src"] for card in cards}) == len(DATA)
    for r in DATA:
        card = by_id[r["id"]]
        flags = card.attrib["data-groups"].split()
        assert ("added" in flags) == (r["dataset"] != "52")
        assert ("pending" in flags) == (r["damage_low_N"] is None)
        assert r["source"] in flags and r["model"] in flags
        assert card.find(".//strong").text == r["name"]
        photo = card.find(".//img").attrib["src"]
        with Image.open(progress / photo) as image:
            assert image.size == (632, 289)
            image.verify()
        fields = settings[r["id"]].findall("td")
        for node in (card.find(".//strong"), fields[0]):
            marks = node.findall('span[@class="asset-ready"]')
            assert len(marks) == int(r["damage_low_N"] is not None)
            if marks:
                assert marks[0].get("aria-label") == "已建好"
        assert fields[0].find("a").attrib["href"] == photo
        assert fields[3].text == f"{r['mass_g']:.2f}"
        assert fields[5].text == f"{r['mu_used']:.3f}"
        assert fields[10].text == (
            "待标定"
            if r["damage_low_N"] is None
            else f"{r['damage_low_N']:g}–{r['damage_high_N']:g}"
        )
        assert fields[12].find("a").attrib["href"] == "../" + r["settings"]


def test_damage_scenarios():
    from dataset_release import damage_priors

    priors = damage_priors.load()
    phone = HERE.parent / "phone_1225"
    with (HERE / "simulation.csv").open(encoding="utf-8-sig") as f:
        table = {r["id"]: r for r in csv.DictReader(f)}
    with (phone / "parameters.csv").open(encoding="utf-8-sig") as f:
        raw = {r["name"]: r for r in csv.DictReader(f)}
    assert set(priors) == {r["id"] for r in DATA[52:100]}
    assert sum(k in raw for k in priors) == 33
    for r in DATA[52:100]:
        key = r["id"]
        cfg = json.loads((ROOT / r["settings"]).read_text())
        ident = cfg["identification"]
        if key in raw:
            main = json.loads((phone / key / "genesis.json").read_text())
            assert (
                main
                == json.loads((phone / key / "physics.json").read_text())["genesis"]
            )
            assert main["identification"]["damage_review"] == ident["damage_review"]
            if r["model"] == "rigid":
                assert cfg == main
            for k in damage_priors.columns(ident):
                assert raw[key][k] == table[key][k]
        review = priors[key]
        assert ident["damage_review"] == review and not review["measured"]
        assert review["name"] == r["name"]
        assert ident["damage_force_N"] == review["range_N"]
        for k, v in damage_priors.columns(ident).items():
            assert r[k] == v and table[key][k] == str(v)


def test_capped_bottle_damage_order():
    """三档水量共享接触材质，瓶壁永久变形的载荷上下限随装量增加。"""
    rows = {r["id"]: r for r in DATA}
    bottles = [rows["clear_water_bottle_" + k] for k in ("empty", "half", "full")]
    assert len({r["mu_used"] for r in bottles}) == 1
    for field in ("mass_g", "damage_low_N", "damage_high_N"):
        empty, half, full = (r[field] for r in bottles)
        assert empty < half < full


def test_pomegranate_release():
    r = next(r for r in NEW if r["id"] == "sq_pomegranate")
    assert r["dataset"] == "Squash" and r["model"] == "fem"
    assert r["quality"]["self_intersecting_faces"] == 0
    assert abs(r["quality"]["relative_volume_change"]) < 0.001
    assert r["quality"]["min_cell_m3"] > 1e-13
    split = json.loads((ROOT / "docs/dataset_100_split.json").read_text())
    assert "h_sq_pomegranate" in split["train"]
    assert not any(r["id"] == "ycb_foam_brick" for r in DATA)


def test_damage_ranking():
    page = (HERE / "damage-ranking.html").read_text()
    marker = "const src="
    payload, _ = json.JSONDecoder().raw_decode(page, page.index(marker) + len(marker))
    with (HERE / "damage_priors.csv").open(encoding="utf-8-sig", newline="") as f:
        assert [payload["header"], *payload["priors"]] == list(csv.reader(f))
    fresh = {row[0] for row in payload["priors"]}
    ranked = payload["items"]
    expected = sorted(
        (r for r in DATA if r["damage_low_N"] is not None),
        key=lambda r: (r["damage_low_N"] + r["damage_high_N"], r["damage_low_N"]),
    )
    assert len(ranked) == 101 and len(fresh) == 48
    assert next(r for r in ranked if r["id"] == "egg_tart_mold")["recommended_N"] == 0.2
    assert payload["pending"] == [r["name"] for r in DATA if r["damage_low_N"] is None]
    for item, row in zip(ranked, expected, strict=True):
        assert item["id"] == row["id"]
        assert item["fresh"] == (row["id"] in fresh)
        info = json.loads((ROOT / row["settings"]).read_text())["identification"]
        review = info["damage_review"]
        assert item["basis"] == review["basis"] == row["damage_basis"]
        assert item["criterion"] == review["criterion"] == row["damage_criterion"]
        assert item["notes"] == review["notes"] and item["notes"].strip()
        assert item["measured"] is review["measured"]
        assert [item["low"], item["high"]] == review["range_N"]
        assert (item["low"], item["high"]) == (
            row["damage_low_N"],
            row["damage_high_N"],
        )
    groups = (HERE / "damage-ranking.md").read_text().splitlines()
    names = [[], []]
    for line in groups:
        if not line.startswith("| ") or line.startswith("| 中点"):
            continue
        _, _, _, old, new, _ = [s.strip() for s in line.split("|")]
        if old != "—":
            assert "**" not in old
            names[0].extend(old.split("、"))
        if new != "—":
            assert new.startswith("**") and new.endswith("**")
            names[1].extend(new[2:-2].split("、"))
    for i in [0, 1]:
        assert names[i] == [r["name"] for r in ranked if r["fresh"] == bool(i)]


def test_damage_input_guards(tmp_path):
    from dataset_release import damage_priors

    src = damage_priors.SOURCE.read_text(encoding="utf-8-sig").splitlines()
    path = tmp_path / "bad.csv"
    for lo, hi in [("0", "5"), ("1", "nan"), ("2", "1"), ("2", "inf")]:
        row = src[1].split(",")
        row[2:4] = [lo, hi]
        path.write_text(src[0] + "\n" + ",".join(row))
        with pytest.raises(ValueError):
            damage_priors.load(path)
    with pytest.raises(ValueError):
        damage_priors.assign(
            {"damage_force_N": [3, 12], "damage_review": {"measured": True}},
            damage_priors.load()["big_cookie"],
        )


def test_local_preview_materials():
    page = HERE / "interactive.html"
    if not page.exists():
        pytest.skip("生成离线三维预览后检查双面材质")

    def materials(glb):
        size = struct.unpack_from("<I", glb, 12)[0]
        return json.loads(glb[20 : 20 + size])["materials"]

    text = page.read_text()
    marker = "const rows="
    models, _ = json.JSONDecoder().raw_decode(text, text.index(marker) + len(marker))
    assert [m["id"] for m in models] == [r["id"] for r in NEW]
    for m in models:
        full = (HERE / "assets" / m["id"] / "visual.glb").read_bytes()
        sides = any(mat.get("doubleSided", False) for mat in materials(full))
        proxy = materials(base64.b64decode(m["model"]))
        assert len(proxy) == 1 and proxy[0].get("doubleSided", False) == sides
        if m["id"] == "ss_pencil_sharpener":
            assert sides


@pytest.mark.parametrize("r", NEW, ids=lambda r: r["id"])
def test_parameters(r):
    d = json.loads((ROOT / r["settings"]).read_text())
    proof = d["identification"]
    assert d["model"] == r["model"]
    assert d["mass_kg"] * 1e3 == pytest.approx(r["mass_g"])
    assert d["density_kg_m3"] * proof["volume_m3"] == pytest.approx(d["mass_kg"])
    assert d["rigid_material"]["friction"] == r["mu_used"] > 0
    assert proof["mu_kind"] == r["mu_kind"]
    assert (
        proof["damage_force_N"]
        == r["damage_force_N"]
        == [r["damage_low_N"], r["damage_high_N"]]
    )
    J = np.array(proof["inertia_at_com_kg_m2"])
    a, b, c = np.linalg.eigvalsh(J)
    assert a > 0 and a + b >= c and np.allclose(J, J.T)
    assert (
        np.max(
            np.abs(proof["center_of_mass_m"]) * 2000 / [r["x_mm"], r["y_mm"], r["z_mm"]]
        )
        < 1
    )
    if r["model"] == "fem":
        mat = d["fem_material"]
        assert mat["E"] == r["E_Pa"] > 0 and 0 < mat["nu"] == r["nu_assumed"] < 0.5
        assert np.sqrt(mat["friction_mu"] * d["hand_coup_friction"]) == pytest.approx(
            r["mu_used"]
        )
        assert proof["nu_kind"] and proof["E_kind"]
        assert (
            r["quality"]["min_cell_m3"] > 0 and r["quality"]["tet_volume_error"] < 1e-4
        )
    if r["id"].startswith("ss_"):
        assert (
            proof["source_mu"] == [1.0] and r["mu_used"] != 1 and proof["source_grasps"]
        )
        assert proof["credit"]["license"].startswith("CC-BY")
    widths = r["screen"]["eligible_mm"]
    assert len(widths) >= 2 and min(widths) >= 38 and max(widths) <= 82
    assert 25 <= r["mass_g"] <= 350 and not r["screen"]["xhand_tested"]
    assert max(r["x_mm"], r["y_mm"], r["z_mm"]) <= 151
    assert r["quality"]["max_bound_diff_mm"] <= 4
    assert all(
        (HERE / "views" / f"{r['id']}_{v}.webp").is_file() for v in [0, 1, 2, 3, "size"]
    )


@pytest.mark.parametrize("r", NEW, ids=lambda r: r["id"])
def test_bundle(r):
    folder = HERE / "assets" / r["id"]
    if not folder.exists():
        pytest.skip("运行 restore.py 补齐本地资产后验证")
    import mujoco as mj
    import trimesh as tm

    # Local rebuilds may differ in compression, face ordering or library versions.
    local = json.loads((folder / "summary.json").read_text())
    assert local["id"] == r["id"] and set(local["files"]) == set(r["files"])
    assert local["mu_used"] == pytest.approx(r["mu_used"])
    assert local["mass_g"] == pytest.approx(r["mass_g"])
    for f, h in local["files"].items():
        assert hashlib.sha256((folder / f).read_bytes()).hexdigest() == h
    model = mj.MjModel.from_xml_path(str(folder / "rigid.xml"))
    assert model.nbody == 2 and model.body_mass[1] * 1e3 == pytest.approx(r["mass_g"])
    assert np.allclose(model.geom_friction[1:, 0], r["mu_used"])
    assert (
        len(np.load(folder / "hulls.npz").files)
        == model.ngeom - 1
        == r["quality"]["convex_parts"]
    )
    mesh = tm.load(folder / "visual.glb", force="scene", process=False)
    assert np.allclose(
        mesh.extents[[0, 2, 1]] * 1e3, [r["x_mm"], r["y_mm"], r["z_mm"]], atol=0.01
    )
    if r["model"] == "fem":
        with np.load(folder / "fem.npz") as data:
            x = data["vertices_m"][data["tetrahedra"]]
            dv = np.linalg.det(x[:, 1:] - x[:, 0, None]) / 6
        assert dv.min() > 0 and dv.sum() * r["density_kg_m3"] * 1e3 == pytest.approx(
            r["mass_g"], rel=1e-4
        )


def test_soft_cup_supplement():
    by_id = {r["id"]: r for r in DATA}
    assert "bath_sponge" not in by_id and "new_13" in by_id
    cup = by_id["soft_cup"]
    assert cup["mass_g"] == pytest.approx(1.36)
    ident = json.loads((ROOT / cup["settings"]).read_text())["identification"]
    contact, press = ident["contact_index"], ident["press"]
    assert (contact["dataset"], contact["episode"]) == ("1228_friction", 1)
    assert contact["measured_on_this_specimen"] and contact["mu"] == cup["mu_used"]
    assert (press["dataset"], press["episode"]) == ("1228_press_index_1", 1)
    assert press["load_N"] == [0.5, 1.25]
    report = json.loads((HERE.parent / "phone_1225/press.json").read_text())
    curves = report["objects"]["soft_cup"]["fit"]["cycle_travel"]
    assert [(c["cycle"], c["role"]) for c in curves] == [
        (1, "fit"), (3, "fit"), (4, "test")
    ]
    # 杯口至杯底之间的中心应为空腔，不能用实心包络替代。
    with np.load(ROOT / cup["assets"]["candidate_tets"]) as data:
        t = data["vertices_m"][data["tetrahedra"]]
        wall = t[t[:, :, 2].max(axis=1) > -0.025]
        assert len(wall) and np.linalg.norm(wall[:, :, :2].mean(axis=1), axis=1).min() > 0.015


def test_calibrated_press_release():
    from dataset_release.phone_1225.indentation import validate

    phone = HERE.parent / "phone_1225"
    report = json.loads((phone / "press.json").read_text())
    samples = {
        r["id"]: r
        for r in DATA
        if r["dataset"] == "phone_1225" and r["body_type"] == "soft"
    }
    assert len(samples) == len(report["objects"]) == 5
    assert sum(r["model"] == "fem" for r in DATA) == 31
    for name, r in samples.items():
        item = report["objects"][name]
        m = validate(phone / name, item)
        cfg = json.loads((ROOT / r["settings"]).read_text())
        assert r["settings"] == r["assets"]["proxy_genesis"]
        assert cfg["model"] == r["model"] == "fem"
        assert cfg["identification"]["press"]["calibrated_material"] is False
        assert r["nu_assumed"] == pytest.approx(np.mean(item["nu_range"]))
        assert cfg["fem_material"]["nu"] == r["nu_assumed"]
        assert cfg["fem_material"]["rho"] == r["density_kg_m3"]
        assert cfg["rigid_hand_friction"] == r["mu_used"]
        assert cfg["density_kg_m3"] * m.volume * 1000 == pytest.approx(r["mass_g"])
        fit = item["fit"]
        assert cfg["fem_material"]["E"] == r["E_Pa"] == fit["E_Pa"] > 0
        assert not fit["at_limit"]
        assert [c["role"] for c in fit["cycle_travel"]] == ["fit", "fit", "test"]
        d, f = np.asarray(item["unit_curve_mm_N_per_MPa"]).T
        loads = np.asarray(fit["load_N"]) * 1e6 / r["E_Pa"]
        assert loads[-1] <= f[-1]
        x = np.interp(loads, np.r_[0, f], np.r_[0, d])
        pred = x - x[0] + fit["hand_mm"]
        np.testing.assert_allclose(pred, fit["predicted_mm"])
        assert np.mean(np.abs(pred - fit["test_mm"])[1:]) == pytest.approx(
            r["E_test_mae_mm"]
        )
