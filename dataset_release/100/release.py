"""汇总已发布的 52 + 33 件及新增 15 件，导出机器可读目录、离线图册与本地包。"""

import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from catalog import BASE, HERE, PHONE, ROOT, SELECT, read, rows, save
from PIL import Image, ImageDraw, ImageFont
from progress import write_progress
from ranking import write_rankings
from scale import comparison, pinch_gaps

from dataset_release import damage_priors

GALLERY = ROOT / "docs_progress/img/dataset_52"
PICS = HERE / "views"
OUTPUT = ROOT / "outputs"


def rel(p):
    return p.resolve().relative_to(ROOT).as_posix()


def number(x):
    return None if x in ("", None) else float(x)


def previous():
    d = read(BASE / "manifest.json")
    old = {r["id"]: r for r in rows(BASE / "simulation.csv")}
    previews = {
        r["id"]: GALLERY / r["image"]
        for r in read(GALLERY / "manifest.json")["objects"]
    }
    out = []
    for a in d["objects"]:
        i = a["id"]
        r = old[i]
        paths = {}
        for k, file in a["asset_paths"].items():
            source = next(
                (p for p in [ROOT / d["root_path"] / file, ROOT / file] if p.is_file()),
                None,
            )
            if source is None:
                raise FileNotFoundError(file)
            paths[k] = rel(source)
        p = Path(paths["path"])
        if p.suffix in (".xml", ".usd"):
            for f in sorted((ROOT / p).parent.rglob("*")):
                if f.is_file() and f.name != p.name:
                    paths[
                        "dependency_" + f.relative_to((ROOT / p).parent).as_posix()
                    ] = rel(f)
        row = {
            k: r[k]
            for k in [
                "id",
                "name",
                "source",
                "model",
                "mu_kind",
                "settings",
                "damage_basis",
                "damage_criterion",
            ]
        }
        for k in [
            "x_mm",
            "y_mm",
            "z_mm",
            "mass_g",
            "density_kg_m3",
            "mu_used",
            "E_Pa",
            "nu_assumed",
            "damage_low_N",
            "damage_high_N",
        ]:
            row[k] = number(r[k])
        row.update(dataset="52", assets=paths, preview=rel(previews[i]))
        out.append(row)
    for r in read(PHONE / "manifest.json")["objects"]:
        i = r["name"]
        if i == "Strawberry":
            if not np.isclose(float(old["012_strawberry"]["mass_g"]), r["mass_g"]):
                raise ValueError("两个目录的同一草莓记录不一致")
            continue
        paths = {k: rel(PHONE / v) for k, v in r["paths"].items()}
        paths["path"] = paths["glb"]
        row = {
            k: r[k]
            for k in [
                "x_mm",
                "y_mm",
                "z_mm",
                "mass_g",
                "density_kg_m3",
                "mu_used",
                "mu_kind",
                "model",
                "body_type",
            ]
        }
        row.update(
            id=i,
            name=r["label"],
            source="phone",
            dataset="phone_1225",
            assets=paths,
            preview=rel(PHONE / i / "preview.jpg"),
            settings=paths["genesis"],
            E_Pa=r["E_Pa"],
            nu_assumed=r["nu_assumed"],
            **{k: r[k] for k in damage_priors.columns({})},
        )
        if r["body_type"] == "soft":
            # Pair density and settings with the mesh actually used in the inverse solve.
            row.update(
                settings=paths["proxy_genesis"],
                density_kg_m3=r["proxy_density_kg_m3"],
                E_method=r["E_method"],
                nu_range=[r["nu_low"], r["nu_high"]],
                E_test_mae_mm=r["E_test_mae_mm"],
            )
        out.append(row)
    return out


def additions():
    PICS.mkdir(exist_ok=True)
    out = []
    reviews = damage_priors.load()
    for i, (_, name, _, az) in SELECT.items():
        path = HERE / "assets" / i
        item = read(path / "summary.json")
        for filename, checksum in item["files"].items():
            if hashlib.sha256((path / filename).read_bytes()).hexdigest() != checksum:
                raise ValueError(filename)
        active = read(path / "genesis.json")
        ident = active["identification"]
        if reviews[i]["name"] != name:
            raise ValueError(i + " 损伤情景名称不一致")
        if (
            ident.get("damage_review") != reviews[i]
            or ident.get("damage_force_N") != reviews[i]["range_N"]
        ):
            damage_priors.assign(ident, reviews[i])
            save(path / "genesis.json", active)
            item["files"]["genesis.json"] = hashlib.sha256(
                (path / "genesis.json").read_bytes()
            ).hexdigest()
            item.update(
                damage_force_N=ident["damage_force_N"], **damage_priors.columns(ident)
            )
            save(path / "summary.json", item)
        for v in range(4):
            shutil.copyfile(path / f"view{v}.webp", PICS / f"{i}_{v}.webp")
        comparison(path / "visual.obj", az, PICS / f"{i}_size.webp")
        settings = HERE / "simulation" / f"{i}.json"
        for k, v in active["geometry"].items():
            if v and k != "units":
                active["geometry"][k] = f"../assets/{i}/" + v
        save(settings, active)
        paths = {
            s: rel(path / k)
            for s, k in {
                "path": "visual.glb",
                "visual_obj": "visual.obj",
                "surface_obj": "surface.obj",
                "rigid_mjcf": "rigid.xml",
                "convex_hulls": "hulls.npz",
                "genesis": "genesis.json",
                "tetrahedra_npz": "fem.npz",
                "material": "visual.mtl",
                "texture": "color.png",
            }.items()
            if (path / k).is_file()
        }
        item.update(
            settings=rel(settings),
            assets=paths,
            preview=rel(PICS / f"{i}_0.webp"),
            grip_mm=item["screen"]["representative_mm"],
            new=True,
        )
        if item["name"] != name:
            raise ValueError(i)
        out.append(item)
    return out


def validate(data, gaps):
    if (
        len(data) != 100
        or len({r["id"].casefold() for r in data}) != 100
        or len({r["name"] for r in data}) != 100
    ):
        raise ValueError("数量或去重检查失败")
    if (
        sum(r["source"] == "phone" for r in data) != 60
        or sum(bool(r.get("new")) for r in data) != 15
    ):
        raise ValueError("来源数量变化")
    for r in data:
        for name in [r["settings"], r["preview"], *r["assets"].values()]:
            if not (ROOT / name).is_file():
                raise FileNotFoundError(name)
        for field in ["x_mm", "y_mm", "z_mm", "mass_g", "mu_used", "density_kg_m3"]:
            if not r[field] or not np.isfinite(r[field]) or r[field] <= 0:
                raise ValueError([r["id"], field])
        if not 0 < (r["damage_low_N"] or 0) < (r["damage_high_N"] or 0) < np.inf:
            raise ValueError(r["id"] + " 缺少有效损伤情景")
        if (
            r["dataset"] == "phone_1225"
            and r["body_type"] == "soft"
            and r["model"] != "fem"
        ):
            raise ValueError(r["id"] + " 软体缺少 FEM 配置")
        if r["model"] == "fem" and not (
            r["E_Pa"] and r["E_Pa"] > 0 and 0 < r["nu_assumed"] < 0.5
        ):
            raise ValueError(r["id"])
        if r.get("new"):
            widths = r["screen"]["eligible_mm"]
            if min(widths) <= gaps["closed"] + 5 or max(widths) >= gaps["open"] - 5:
                raise ValueError(r["id"])


def sheet(data):
    img = Image.new("RGB", (3 * 666 + 18, 5 * 430 + 118), "#ecf0f2")
    d = ImageDraw.Draw(img)
    path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"

    def font(size):
        return ImageFont.truetype(path, size)

    d.text((25, 10), "新增 15 件   /   XHand 等比例对照", fill="#143441", font=font(36))
    d.text(
        (26, 66),
        "全部使用相同正交比例。夹宽取源夹爪记录或实物网格的中段截面，仅供尺寸初筛。",
        fill="#47626e",
        font=font(20),
    )
    for n, r in enumerate(data):
        x, y = 18 + n % 3 * 666, 105 + n // 3 * 430
        img.paste(Image.open(PICS / (r["id"] + "_size.webp")), (x, y))
        d.rectangle((x, y + 354, x + 647, y + 412), fill="white")
        d.text((x + 14, y + 362), r["name"], font=font(24), fill="#173343")
        dims = " × ".join(f"{r[k]:.0f}" for k in ["x_mm", "y_mm", "z_mm"])
        d.text(
            (x + 208, y + 367),
            f"{dims} mm     夹宽 {r['grip_mm']:.1f} mm     {r['mass_g']:.1f} g",
            font=font(19),
            fill="#2f6261",
        )
    img.save(HERE / "size_check.webp", quality=92)


def archive(data):
    OUTPUT.mkdir(exist_ok=True)
    include = {p for p in HERE.iterdir() if p.is_file() and not p.name.startswith(".")}
    include.update(
        PHONE / p
        for p in (
            "sliding.json",
            "friction.html",
            "sections.png",
            "manifest.json",
            "sources.json",
            "press.json",
            "press.html",
            "parameters.csv",
            "index.html",
            "README.md",
        )
    )
    # 手机图册另含沿用旧编号的草莓。保留图册内相对链接。
    for entry in read(PHONE / "manifest.json")["objects"]:
        include.update(PHONE / file for file in entry["paths"].values())
        include.add(PHONE / entry["name"] / "preview.jpg")
    # 旧批次的本地模型会留在 assets 下，只打包当前清单中的物体。
    for r in data:
        if r.get("new"):
            folder = HERE / "assets" / r["id"]
            include.add(folder / "summary.json")
            include.update(folder / name for name in r["files"])
            include.update(PICS / f"{r['id']}_{v}.webp" for v in (0, 1, 2, 3, "size"))
    include.update(
        ROOT / s
        for r in data
        for s in [r["preview"], r["settings"], *r["assets"].values()]
    )
    include.add(ROOT / "docs/squash_class_properties_v1.csv")
    out = OUTPUT / "dataset_100.zip"
    with zipfile.ZipFile(
        out.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:
        for p in sorted(include):
            z.write(p, rel(p))
    with zipfile.ZipFile(out.with_suffix(".tmp")) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(bad)
    out.with_suffix(".tmp").replace(out)
    print("ZIP 校验通过", out, len(include), out.stat().st_size)


def publish(pack=False):
    from dataset_release.phone_1225.build import refresh_damage

    reviews = damage_priors.load()
    expected = {
        r["name"]: r["label"]
        for r in read(PHONE / "manifest.json")["objects"]
        if r["name"] != "Strawberry"
    }
    expected.update({k: spec[1] for k, spec in SELECT.items()})
    if {k: v["name"] for k, v in reviews.items()} != expected:
        raise ValueError("损伤初估表与本批物体不匹配，请检查编号和名称")
    refresh_damage(reviews)
    prior = previous()
    fresh = additions()
    data = prior + fresh
    gaps = pinch_gaps()
    validate(data, gaps)
    save(
        HERE / "manifest.json",
        {
            "object_count": len(data),
            "phone": 60,
            "simulation": 40,
            "new_count": 15,
            "reference_pinch_gap_mm": gaps,
            "xhand_grasp_tested_new": False,
            "root": "repository",
            "objects": data,
        },
    )
    cols = [
        "id",
        "name",
        "source",
        "dataset",
        "model",
        "x_mm",
        "y_mm",
        "z_mm",
        "mass_g",
        "density_kg_m3",
        "mu_used",
        "mu_kind",
        "E_Pa",
        "nu_assumed",
        "damage_low_N",
        "damage_high_N",
        "damage_basis",
        "damage_criterion",
        "grip_mm",
        "settings",
    ]
    with (HERE / "simulation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, cols + ["asset"], extrasaction="ignore", lineterminator="\n"
        )
        w.writeheader()
        for r in data:
            values = {
                k: (float(f"{v:.10g}") if isinstance(v, float) else v)
                for k, v in r.items()
            }
            w.writerow(dict(values, asset=r["assets"]["path"]))
    from viewer import credits, generate

    credits()
    generate(fresh)
    sheet(fresh)
    slim = [
        {
            k: v
            for k, v in r.items()
            if k not in ("assets", "files", "quality", "screen")
        }
        for r in fresh + prior
    ]
    for row in slim:
        if row["id"] in reviews:
            row["damage_note"] = reviews[row["id"]]["notes"]
    html = (HERE / "template.html").read_text()
    (HERE / "index.html").write_text(
        html.replace(
            "/*DATA*/[]",
            json.dumps(slim, ensure_ascii=False, separators=(",", ":")).replace(
                "<", "\\u003c"
            ),
        )
    )
    write_rankings(data)
    write_progress(data)
    print("100 件目录通过", gaps)
    if pack:
        archive(data)
