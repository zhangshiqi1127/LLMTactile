"""汇编已完成的手机重建，独立于 52 件清单和原有训练划分。"""

import argparse
import csv
import html
import json
import shutil
import statistics
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "52"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/phone_mesh")]
from batch import inspect
from export import geometry_check
from fill import filled_inertia, split_inertia

from dataset_release import damage_priors
from dataset_release.phone_1225 import indentation, sliding
from scripts.phone_physics.assets import digest, geometry, simulator


def read(p):
    return json.loads(p.read_text())


def save(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def references():
    heldout = {
        item["dataset_id"]
        for item in read(ROOT / "docs/dataset_phone15_split.json")["test"]
    }
    with (BASE / "simulation.csv").open(encoding="utf-8-sig") as f:
        return {r["id"]: r for r in csv.DictReader(f) if r["id"] not in heldout}


def contact(family, groups, ref):
    source = groups[family]
    mu = {i: float(ref[i]["mu_used"]) for i in source}
    return {
        "family": family,
        "source": "dataset_release/52/simulation.csv",
        "donors": mu,
        "donor_methods": {i: ref[i]["mu_kind"] for i in source},
        "mu": statistics.median(mu.values()),
        "range_of_donors": [min(mu.values()), max(mu.values())],
        "measured_on_this_specimen": False,
    }


def estimate(src, spec, groups, ref, record, dataset):
    obj = read(src / "object.json")
    name = obj["name"]
    info = read(src / "asset/info.json")
    geom, mesh = geometry(name, src)
    geom["file"] = name + "_surface.ply"
    mass = obj["mass_g"] / 1000
    if not mass > 0 or obj["mass_g"] != info["mass_g"]:
        raise ValueError(name + " 称重不一致")
    c, I = mesh.center_mass, mesh.moment_inertia * mass / mesh.volume
    model = "uniform_volume"
    liquid = None
    split = None
    if profile := info["material"].get("transparent_profile"):
        c, I, liquid = filled_inertia(mesh, obj["mass_g"], profile)
        model = "upright_shell_and_liquid"
    if parts := spec.get("density_split"):
        c, I, rest = split_inertia(mesh, mass, **parts)
        split = {**parts, "other_density_kg_m3": rest}
        model = "two_densities"
    prop = contact(spec["surface"], groups, ref)
    prop["kind"] = "surface_analogy"
    damage = None
    if prev := spec.get("previous"):
        prior = read(BASE / "simulation" / (prev + ".json"))
        prop.update(kind="previous_specimen", mu=prior["rigid_hand_friction"])
        damage = prior["identification"]["damage_N"]
    prop = sliding.contact_fit(prop, record, name, dataset)
    scenario = spec.get("simulation_friction")
    selected = {"mass_kg": mass, "model": "rigid", "friction": scenario["mu"] if scenario else prop["mu"]}
    zones = []
    for region, family, axis, start, end in spec.get("zones", []):
        zones.append(
            {
                "region": region,
                "axis": axis,
                "range_normalized": [start, end],
                "index_sliding": (
                    prop if prop.get("zone") == region else contact(family, groups, ref)
                ),
                "damage_force_N": None,
            }
        )
    elastic = None
    if donor := spec.get("elastic_donor"):
        if obj["body_type"] != "soft":
            raise ValueError(name + " 未标为软体")
        elastic = {
            "donor": donor,
            "E_Pa": float(ref[donor]["E_Pa"]),
            "nu": float(ref[donor]["nu_assumed"]),
            "kind": "analogy_only",
        }
    ident = {
        "distribution": model,
        "center_of_mass_m": c.tolist(),
        "inertia_at_com_kg_m2": I.tolist(),
        "liquid": liquid,
        "density_split": split,
        "contact_index": prop,
        "zones": zones,
        "damage_force_N": damage,
        "static_friction": None,
        "table_friction": None,
        "elastic_prior": elastic,
    }
    if scenario:
        ident["simulation_friction"] = scenario
    if damage is None and obj["body_type"] == "rigid":
        damage_priors.assign(ident, damage_priors.load()[name])
    gen = simulator(selected, geom["volume_m3"])
    gen["identification"] = ident
    notes = [
        "质量来自称重，尺寸含估计。密度按碰撞体积折算，质心和惯量来自假设的质量分布。"
    ]
    if prop.get("episode"):
        src_label = "共用外壳记录" if prop["kind"] == "index_shared" else "食指滑动记录"
        notes.append(
            f"{src_label} {prop['dataset']} 第 {prop['episode']} 条，{sliding.STATUS[prop['quality']]}。静摩擦、桌面摩擦和损伤未标定。"
        )
        notes.extend(prop["notes"])
        if scenario:
            notes.append(scenario["note"])
    else:
        notes.append(
            "沿用上一样品的滑动和损伤区间。"
            if damage
            else "滑动系数使用相近表面初值，未测本件摩擦及损伤。"
        )
    if obj["body_type"] == "soft":
        notes.append(
            "暂用刚体。弹性参数仅供初始化。"
            if elastic
            else "暂用刚体。缺少相似按压数据，弹性未定。"
        )
    if zones:
        notes.append(
            "默认选用 "
            + (prop.get("zone") or spec["surface"])
            + "。局部候选单列，整件刚体材质不会自动切换。"
        )
    if model != "uniform_volume":
        notes.append(
            "单密度配置只匹配总质量。使用分布估计时需在仿真器中显式指定质心和惯量。"
        )
    return {
        "name": name,
        "version": src.name,
        "body_type": obj["body_type"],
        "measured_mass_kg": mass,
        "selected": selected,
        "density_kg_m3": gen["density_kg_m3"],
        "mesh": geom,
        "genesis": gen,
        "notes": notes,
    }


def render_preview(job):
    """用同一光照从发布的 GLB 生成六视图，避免混用各轮缓存。"""
    from comparison import visual
    from report import preview

    src, dest = job
    data, tex, style = visual(dest, dest.name, read(dest / "info.json"))
    with TemporaryDirectory() as tmp:
        preview(Path(tmp), read(src / "config.json") | {"appearance": style}, data, tex)
        with Image.open(Path(tmp) / "preview.jpg") as img:
            img.thumbnail((960, 640), Image.Resampling.LANCZOS)
            img.save(dest / "preview.jpg", quality=92)


def build(source):
    recipe = read(HERE / "sources.json")
    evidence = read(HERE / "sliding.json")
    lookup = sliding.assignments(evidence, recipe["items"])
    ref = references()
    entries = []
    table = []
    for name, spec in recipe["items"].items():
        src = source / spec["result"]
        result = inspect(src)
        dest = HERE / name
        dest.mkdir(exist_ok=True)
        obj = read(src / "object.json")
        if name != result["name"] or name != obj["name"]:
            raise ValueError(name)
        phys = estimate(
            src,
            spec,
            recipe["contact_donors"],
            ref,
            lookup.get(name),
            evidence["dataset"],
        )
        if name != spec.get("visual_source", name) and (
            obj["mass_g"] != spec["mass_g"]
            or read(src / "asset/info.json")["visual_source"]
            != recipe["items"][spec["visual_source"]]["result"]
        ):
            raise ValueError(name + " 来源不符")
        for ext in (".glb", "_surface.ply"):
            shutil.copyfile(src / "asset" / (name + ext), dest / (name + ext))
        for rel in ("object.json", "reconstruction.json", "asset/info.json"):
            shutil.copyfile(src / rel, dest / Path(rel).name)
        phys["visual_sha256"] = digest(dest / (name + ".glb"))
        save(dest / "physics.json", phys)
        save(dest / "genesis.json", phys["genesis"])
        i = phys["genesis"]["identification"]
        elastic = i["elastic_prior"] or {}
        water = i["liquid"] or {}
        xyz = phys["mesh"]["dimensions_mm"]
        rec = {
            "name": name,
            "label": spec["label"],
            "version": src.name,
            "body_type": obj["body_type"],
            "model": "rigid",
            "mass_g": obj["mass_g"],
            **{k + "_mm": round(s, 3) for k, s in zip("xyz", xyz)},
            "density_kg_m3": round(phys["density_kg_m3"], 3),
            **{
                "com_" + k + "_mm": round(s * 1000, 4)
                for k, s in zip("xyz", i["center_of_mass_m"])
            },
            "mass_model": i["distribution"],
            "water_g": water.get("net_mass_g"),
            "level_mm": (
                round(water["height_from_base_mm"], 2)
                if water.get("height_from_base_mm")
                else None
            ),
            **sliding.columns(i["contact_index"], i.get("simulation_friction")),
            "E_prior_Pa": elastic.get("E_Pa"),
            "nu_prior": elastic.get("nu"),
            "E_source": elastic.get("donor"),
            "frames": result["holdout_count"],
            "silhouette_iou": round(result["fitted"]["iou"], 5),
            "texture_ncc": (
                None if result["tinted"] else result["fitted"]["texture_ncc"]
            ),
            "uv_unobserved": result["fill"],
            "fixed_shape": read(src / "reconstruction.json").get("fixed_shape", False),
            "notes": result["notes"],
            **damage_priors.columns(i),
        }
        table.append(rec)
        entries.append(
            {
                **rec,
                "mesh": result["mesh"],
                "material": result["material"],
                "inferred_axes": [
                    k for k in ("width", "depth", "height") if not obj.get(k + "_mm")
                ],
                "paths": {
                    "glb": f"{name}/{name}.glb",
                    "ply": f"{name}/{name}_surface.ply",
                    "physics": f"{name}/physics.json",
                    "genesis": f"{name}/genesis.json",
                    "guide": f"{name}/reconstruction.json",
                },
                "warnings": result["warnings"] + phys["notes"],
            }
        )
    jobs = [(source / r["version"], HERE / r["name"]) for r in entries]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(render_preview, jobs))
    with (HERE / "parameters.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    save(
        HERE / "manifest.json",
        {
            "objects": entries,
            "object_count": len(entries),
            "frame": "bounding-box center, +Z up (PLY), +Y up (GLB), m",
            "split": None,
        },
    )
    sliding.report(HERE, entries, lookup)
    refresh_damage(damage_priors.load())


def refresh_damage(reviews):
    """只刷新已发布的参数，不要求本地有原始视频、重建缓存或触觉记录。"""
    data = read(HERE / "manifest.json")
    with (HERE / "parameters.csv").open(encoding="utf-8-sig") as f:
        fields = next(csv.reader(f))
    report = read(HERE / "press.json")
    changed = False
    for row in data["objects"]:
        before = dict(row, paths=row["paths"].copy())
        name = row["name"]
        cfg = HERE / row["paths"]["genesis"]
        params = HERE / row["paths"]["physics"]
        gen, phys = read(cfg), read(params)
        if gen != phys["genesis"]:
            raise ValueError(name + " 两份仿真配置不一致")
        ident = gen["identification"]
        if name in reviews:
            damage_priors.assign(ident, reviews[name])
        phys["genesis"] = gen
        if row["body_type"] == "soft":
            proxy = indentation.apply(HERE / name, phys, row, report)
            save(HERE / name / "proxy_genesis.json", proxy)
            gen = phys["genesis"]
        else:
            row.update(dict.fromkeys(indentation.COLUMNS))
        if phys != read(params):
            save(params, phys)
            save(cfg, gen)
            changed = True
        changed |= before != row
        cols = damage_priors.columns(ident)
        if any(k not in row or row[k] != v for k, v in cols.items()):
            row.update(cols)
            changed = True
    if changed:
        save(HERE / "manifest.json", data)
        fields.extend(k for k in damage_priors.columns({}) if k not in fields)
        fields.extend(k for k in indentation.COLUMNS if k not in fields)
        with (HERE / "parameters.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            w.writerows(data["objects"])
    page(HERE, data["objects"], False)
    indentation.page(HERE, data["objects"], report)


def page(dest, items, local, compare=False):
    cards = []
    for j, r in enumerate(items, 1):
        name = r["name"]
        paths = r["paths"]
        link = f"{name}/viewer.html" if local else f"{name}/preview.jpg"
        extra = f'<a href="{name}/{name}.obj">OBJ</a>' if local else ""
        if local and (dest / name / "compare.html").is_file():
            extra += f'<a href="{name}/compare.html">实拍对照</a>'
        elif compare:
            extra += f'<a href="compare.html#{name}">新旧对照</a>'
        quality = r["silhouette_iou"]
        weak = ' class="weak"' if quality < 0.85 else ""
        status = ("共用 · " if r["mu_kind"] == "index_shared" else "") + sliding.STATUS[
            r["mu_quality"]
        ]
        if r["mu_kind"] == "literature_static_upper":
            status = "文献静摩擦上限"
        water = f"　·　水位 {r['level_mm']:g} mm" if r["level_mm"] else ""
        damage = "损伤区间待定"
        if r.get("damage_low_N") is not None:
            origin = "沿用" if r["damage_basis"] == "previous_specimen" else "初估"
            damage = f"损伤力{origin} {r['damage_low_N']:g}–{r['damage_high_N']:g} N"
        if r.get("E_Pa"):
            damage += f'<br><a href="press.html#{name}">E {r["E_Pa"] / 1000:.3g} kPa　ν {r["nu_assumed"]:.2f} · 按压对照</a>'
        cards.append(
            f"""<article id="{name}" data-soft="{int(r["body_type"] == "soft")}" data-weak="{int(quality < 0.85)}">
        <a class="shot" href="{link}"><img width="960" height="640" loading="lazy" src="{name}/preview.jpg" alt="{r["label"]}六视图"></a>
        <section><div class="id">{j:02d}　/　{name}</div><h2>{r["label"]} <b>{r["mass_g"]:g} g</b></h2>
        <div>{r["x_mm"]:g} × {r["y_mm"]:g} × {r["z_mm"]:g} mm{water}</div>
        <div class="score"><span{weak}>轮廓 IoU {quality:.1%}</span>　<a href="friction.html#{name}">μ {r["mu_used"]:.3f} · {status}</a></div>
        <div class="score">{damage}　{html.escape(r.get("damage_criterion") or "")}</div>
        <nav><a href="{link}">{"旋转与对照" if local else "六视图"}</a><a href="{paths["glb"]}">GLB</a>{extra}<a href="{paths["ply"]}">PLY</a><a href="{paths["physics"]}">参数</a></nav>
        <details><summary>建模说明</summary>{html.escape(r["notes"])}<p>{html.escape(" ".join(r["warnings"][1:]))}</p></details></section></article>"""
        )
    template = (HERE / "template.html").read_text()
    if compare:
        template = template.replace(
            '<nav><a href="sections.png">',
            '<nav><a href="compare.html#folding_umbrella/p1">实拍与新旧外观</a><a href="sections.png">',
        )
    (dest / "index.html").write_text(
        template.replace("__CARDS__", "".join(cards)).replace(
            "__COUNT__", str(len(cards))
        )
    )


def portable(source, target, previous=None):
    data = read(HERE / "manifest.json")
    target.mkdir(exist_ok=False, parents=True)
    for f in (
        "manifest.json",
        "parameters.csv",
        "sources.json",
        "README.md",
        "sections.png",
        "friction.html",
        "sliding.json",
        "press.json",
        "press.html",
    ):
        shutil.copyfile(HERE / f, target / f)
    for row in data["objects"]:
        name = row["name"]
        out = target / name
        src = source / row["version"]
        if digest(src / "asset" / f"{name}.glb") != digest(
            HERE / row["paths"]["glb"]
        ) or read(src / "asset/info.json") != read(HERE / name / "info.json"):
            raise ValueError(name + " 本地版本与已发布模型不同")
        shutil.copytree(HERE / name, out)
        for p in (src / "asset").iterdir():
            if p.suffix in (".png", ".mtl", ".obj"):
                shutil.copyfile(p, out / p.name)
        if (src / "compare.html").is_file():
            shutil.copyfile(src / "compare.html", out / "compare.html")
        for rel in (
            "viewer.html",
            "comparison.jpg",
            "photos.jpg",
            "quality.json",
            "benchmark/metrics.json",
        ):
            shutil.copyfile(src / rel, out / Path(rel).name)
    if previous:
        from comparison import write_comparison

        write_comparison(source, previous, target, data["objects"])
    page(target, data["objects"], True, compare=bool(previous))
    verify(target, with_obj=True)
    archive = target.with_suffix(".zip")
    with zipfile.ZipFile(
        archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as bundle:
        for p in sorted(target.rglob("*")):
            if p.is_file():
                bundle.write(p, p.relative_to(target))
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip():
            raise ValueError("压缩包校验失败")
    print(archive)


def verify(base, with_obj=False):
    data = read(base / "manifest.json")
    specs = read(base / "sources.json")["items"]
    report = read(base / "press.json")
    evidence = read(base / "sliding.json")
    lookup = sliding.assignments(evidence, specs)
    entries = {r["name"]: r for r in data["objects"]}
    if (
        entries.keys() != specs.keys()
        or len(entries) != len(data["objects"])
        or len(entries) != data["object_count"]
    ):
        raise ValueError("清单重名或缺件")
    with (base / "parameters.csv").open(encoding="utf-8-sig") as fp:
        table = list(csv.DictReader(fp))
    if len(table) != len(entries):
        raise ValueError("参数表条数不符")
    for record, row in zip(table, entries.values(), strict=True):
        if any(
            value != ("" if row[k] is None else str(row[k]))
            for k, value in record.items()
        ):
            raise ValueError(row["name"] + " 参数表与清单不一致")
    props = {}
    for name, row in entries.items():
        loc = base / name
        src = row["paths"]
        phys = read(base / src["physics"])
        gen = read(base / src["genesis"])
        obj = read(loc / "object.json")
        ply, glb = base / src["ply"], base / src["glb"]
        mesh = trimesh.load(ply, process=False)
        vis = trimesh.load(glb, process=False, force="mesh")
        meta = read(loc / "info.json")
        mass = row["mass_g"] / 1000
        prop = gen["identification"]["contact_index"]
        expected = sliding.contact_fit(
            prop.get("prior", prop), lookup.get(name), name, evidence["dataset"]
        )
        scenario = specs[name].get("simulation_friction")
        if gen["identification"].get("simulation_friction") != scenario:
            raise ValueError(name + " 仿真摩擦来源不一致")
        if prop != expected or any(
            row[k] != v for k, v in sliding.columns(prop, scenario).items()
        ):
            raise ValueError(name + " 摩擦记录与发布值不一致")
        if prop.get("zone") and not any(
            z["region"] == prop["zone"] and z["index_sliding"] == prop
            for z in gen["identification"]["zones"]
        ):
            raise ValueError(name + " 分区接触系数不一致")
        # Validate geometry from disk in metres, before unit conversions.
        raw = trimesh.Trimesh(vis.vertices, vis.faces, process=False)
        raw.merge_vertices(digits_vertex=10)
        models = [mesh, raw]
        if with_obj:
            other = trimesh.load(
                loc / f"{name}.obj", process=False, force="mesh", skip_materials=True
            )
            obj_mesh = trimesh.Trimesh(other.vertices, other.faces, process=False)
            obj_mesh.merge_vertices(digits_vertex=10)
            np.testing.assert_allclose(obj_mesh.bounds, mesh.bounds, atol=1e-7)
            np.testing.assert_allclose(obj_mesh.volume, mesh.volume, rtol=1e-5)
            models.append(obj_mesh)
            with Image.open(loc / "skin.png") as tex:
                np.testing.assert_array_equal(
                    np.asarray(tex.convert("RGB")),
                    np.asarray(vis.visual.material.baseColorTexture)[:, :, :3],
                )
        for model in models:
            if (
                geometry_check(model, expected_handles=meta.get("expected_handles", 0))
                != row["mesh"]
            ):
                raise ValueError(name + " 发布网格几何和记录不一致")
        if not (
            digest(ply) == phys["mesh"]["sha256"]
            and digest(glb) == phys["visual_sha256"]
            and name == obj["name"] == phys["name"]
            and row["version"] == specs[name]["result"] == phys["version"]
            and gen["rigid_hand_friction"]
            == row["mu_used"]
            == phys["selected"]["friction"]
            == gen["rigid_material"]["friction"]
            == gen["environment_kwargs"]["robot_friction"]
            == gen["environment_kwargs"]["cube_friction"]
            and mesh.is_volume
            and mesh.body_count == 1
            and row["mesh"]["self_intersecting_faces"] == 0
            and mesh.euler_number == row["mesh"]["euler"]
            and len(vis.faces) == len(mesh.faces)
            and meta["mass_g"] == obj["mass_g"] == row["mass_g"]
            and gen == phys["genesis"]
            and gen["mass_kg"] == mass
            and np.isclose(gen["density_kg_m3"] * mesh.volume, mass)
        ):
            raise ValueError(name + " 质量或几何校验失败")
        np.testing.assert_allclose(mesh.extents * 1000, meta["xyz_mm"], atol=1e-4)
        np.testing.assert_allclose(vis.extents[[0, 2, 1]], mesh.extents, atol=1e-7)
        ident = gen["identification"]
        center = np.array(ident["center_of_mass_m"])
        I = np.array(ident["inertia_at_com_kg_m2"])
        eig = np.linalg.eigvalsh(I)
        if not (
            np.all(center > mesh.bounds[0])
            and np.all(center < mesh.bounds[1])
            and eig[0] > 0
            and eig[-1] < eig[:2].sum()
            and np.allclose(I, I.T)
        ):
            raise ValueError(name + " 质心或惯量无效")
        if ident["density_split"]:
            split = specs[name]["density_split"]
            c, tensor, _ = split_inertia(mesh, mass, **split)
            np.testing.assert_allclose(c, center, atol=1e-10)
            np.testing.assert_allclose(tensor, I, atol=1e-10)
        if cutoff := meta.get("material", {}).get("alpha_cutoff"):
            mat = vis.visual.material
            if (
                mat.alphaMode != "MASK"
                or mat.baseColorTexture.mode != "RGBA"
                or not np.isclose(mat.alphaCutoff, cutoff)
            ):
                raise ValueError(name + " 网纱材质缺少镂空阈值")
            holes = np.asarray(mat.baseColorTexture)[:, :, 3] < 255 * cutoff
            if holes.all() or not holes.any():
                raise ValueError(name + " 网纱透明通道没有变化")
        if ident["liquid"]:
            c, I, _ = filled_inertia(
                mesh, row["mass_g"], meta["material"]["transparent_profile"]
            )
            np.testing.assert_allclose(c, center, atol=1e-10)
            np.testing.assert_allclose(I, ident["inertia_at_com_kg_m2"], atol=1e-10)
            mat = vis.visual.material
            if (
                mat.alphaMode != "BLEND"
                or mat.baseColorTexture.mode != "RGBA"
                or np.ptp(np.asarray(mat.baseColorTexture)[:, :, 3]) < 100
            ):
                raise ValueError(name + " 透明度丢失")
        if row["body_type"] == "soft":
            proxy = indentation.apply(loc, phys, row.copy(), report)
            if (
                proxy != read(loc / "proxy_genesis.json")
                or gen != phys["genesis"]
                or row["E_Pa"] != proxy["fem_material"]["E"]
                or row["nu_assumed"] != proxy["fem_material"]["nu"]
            ):
                raise ValueError(name + " 软体发布参数不一致")
        props[name] = phys
    for name, item in specs.items():
        if orig := item.get("visual_source"):
            a, b = props[name], props[orig]
            if not (
                a["mesh"]["sha256"] == b["mesh"]["sha256"]
                and a["visual_sha256"] == b["visual_sha256"]
                and a["selected"]["friction"] == b["selected"]["friction"]
                and item["mass_g"] == entries[name]["mass_g"]
            ):
                raise ValueError(name + " 同外观变体不一致")
    bottles = [props["clear_water_bottle_" + k] for k in ("empty", "half", "full")]
    fluid = [p["genesis"]["identification"] for p in bottles]
    if not (
        len({p["mesh"]["sha256"] for p in bottles}) == 1
        and len({p["visual_sha256"] for p in bottles}) == 3
        and fluid[0]["liquid"]["height_from_base_mm"] is None
        and fluid[1]["liquid"]["height_from_base_mm"]
        < fluid[2]["liquid"]["height_from_base_mm"]
        and fluid[1]["center_of_mass_m"][2] < fluid[2]["center_of_mass_m"][2]
    ):
        raise ValueError("三瓶外形、液位或质心异常")
    print(f"{len(entries)} 份资产和物理记录通过回读校验。", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--source", type=Path, help="各版本目录的父目录。省略时只验证已发布文件。"
    )
    ap.add_argument("--portable", type=Path, help="新建本地完整目录和 ZIP")
    ap.add_argument(
        "--previous", type=Path, help="上一版目录，仅为本地离线包生成同视角对照"
    )
    ap.add_argument("--press", type=Path, help="导入审核后的完整批次按压报告")
    ap.add_argument(
        "--friction",
        type=Path,
        nargs="+",
        help="原批次和补录批次的摩擦输出目录，与 --source 同用",
    )
    args = ap.parse_args()
    if args.friction:
        if not args.source:
            ap.error("--friction 需要 --source 以同步资产配置")
        evidence = sliding.combine(
            [read(base / "sliding.json") for base in args.friction],
            read(HERE / "sources.json")["items"],
        )
        save(HERE / "sliding.json", evidence)
    if args.press:
        indentation.import_report(args.press)
        refresh_damage(damage_priors.load())
    if args.source:
        build(args.source)
    verify(HERE)
    if args.portable:
        portable(
            args.source or ROOT / "outputs/phone_mesh", args.portable, args.previous
        )
