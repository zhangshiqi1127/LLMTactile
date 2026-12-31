"""从全量清单生成进度页。图片与参数表共用同一批记录，可直接离线查看。"""

from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from catalog import BASE, ROOT, read, rows
from PIL import Image
from scale import progress_card

DOC = ROOT / "docs_progress"
CARDS = DOC / "img/dataset_100"
KINDS = {
    "literature_static_upper": "文献静摩擦上限",
    "index_sliding": "食指滑动",
    "paired_candidate": "滑动配对",
    "previous_specimen": "前一样品",
    "index_shared": "同款共用",
    "single_trial": "单组",
    "surface_analogy": "表面类比",
    "reference": "参考",
    "hand_prior": "手指先验",
    "plastic_index_proxy": "塑料类比",
    "metal_index_proxy": "金属类比",
    "wood_reference_proxy": "木质类比",
    "Squash_class_GelSight": "同类果蔬",
}


def images(data):
    """前批卡片保持原视角。新增模型与同一只手共用零位姿、地面和比例。"""
    CARDS.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (632, 289), "#f4f7f8")
    with Image.open(DOC / "img/dataset_51/new_21.webp") as reference:
        canvas.paste(reference.crop((0, 0, 310, 289)))
    result = {}
    for r in data:
        if r["dataset"] == "52":
            path = ROOT / r["preview"]
        else:
            path = CARDS / (r["id"] + ".webp")
            progress_card(r, ROOT, canvas).save(path, quality=93)
        with Image.open(path) as image:
            if image.size != canvas.size:
                raise ValueError(f"等比例卡片尺寸不一致 {path}")
        result[r["id"]] = path.relative_to(DOC).as_posix()
    return result


def fmt(value, digits=2):
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def item(r, image, reference):
    key = r["id"]
    name = escape(r["name"])
    size = " × ".join(fmt(r[k + "_mm"], 1) for k in "xyz")
    mass = f"{r['mass_g']:.2f}"
    friction = f"{r['mu_used']:.3f}"
    kind = KINDS[r["mu_kind"]]
    source = "手机重建" if r["source"] == "phone" else "仿真来源"
    fem = r["model"] == "fem"
    # 对勾仅表示仿真字段齐备，包含估计值。
    pending = r["damage_low_N"] is None
    mark = (
        ""
        if pending
        else '<span class="asset-ready" role="img" aria-label="已建好" title="已建好 · 仿真参数已齐，含估计值"></span>'
    )
    damage = (
        "待标定" if pending else f"{fmt(r['damage_low_N'])}–{fmt(r['damage_high_N'])}"
    )
    if pending:
        model = "暂按刚体"
    else:
        model = "FEM 软体" if fem else "刚体"
    evidence = f"../dataset_release/52/evidence.html#{key}"
    extra = ""
    if "report" in r["assets"]:
        evidence = "../" + r["assets"]["report"]
        extra = (
            f'<a href="../{r["assets"]["viewer"]}">旋转模型</a>'
            f'<a href="{evidence}">摩擦与按压</a>'
        )
    elif r["dataset"] == "phone_1225":
        evidence = f"../dataset_release/phone_1225/friction.html#{key}"
        extra = (
            f'<a href="../dataset_release/phone_1225/index.html#{key}">六视图与模型</a>'
        )
        if fem:
            extra += (
                f'<a href="../dataset_release/phone_1225/press.html#{key}">按压</a>'
            )
    elif r.get("new"):
        evidence = "../dataset_release/100/README.md#参数依据"
        extra = f'<a href="../dataset_release/100/index.html#{key}">多视角对照</a>'
    elif (
        r["preview"].startswith("docs_progress/img/dataset_52/")
        and r["source"] == "phone"
    ):
        folder = Path(r["assets"]["path"]).stem
        extra = f'<a href="../dataset_release/52/index.html#{folder}">旋转模型</a>'

    flags = [r["source"], r["model"], "pending" if pending else "rated"]
    flags.append("base" if r["dataset"] == "52" else "added")
    card = f"""<figure data-id="{key}" data-groups="{" ".join(flags)}">
<a class="photo" href="{image}" aria-label="放大{name}与 XHand 的对照图"><img loading="lazy" width="632" height="289" src="{image}" alt="{name}与 XHand 等比例外观" /></a>
<figcaption><div><strong>{name}{mark}</strong><small>{source}</small></div>
<span>{size} mm · {mass} g</span>
<div><span>{model} · μ {friction}</span><b>{damage}{"" if pending else " N"}</b></div>
<nav>{extra}<a href="../{r["settings"]}">配置</a></nav></figcaption></figure>"""

    ref = reference.get(key, {}).get("mu_reference")
    if key == "phone_spray_bottle":
        ref = None
    review = reference.get(key, {}).get("review")
    if not review and r["dataset"] != "52":
        evidence_record = read(ROOT / r["settings"])["identification"].get(
            "damage_review"
        )
        review = (evidence_record or {}).get("notes") or r.get("feature")
        if r.get("damage_recommended_N") is not None:
            review = f"建议阈值 {r['damage_recommended_N']:.2f} N。{review}"
    cells = [
        f'<a href="{image}" class="photo">{name}</a>{mark}',
        f"{source} · {model}",
        size,
        mass,
        f"{float(ref):.3f}" if ref else "—",
        friction,
        f'<a href="{evidence}">{kind}</a>',
        fmt(r["E_Pa"] / 1000) if fem else "—",
        fmt(r["nu_assumed"], 3) if fem else "—",
        fmt(r["density_kg_m3"], 1),
        damage,
        escape(r["damage_criterion"] or "按压和损伤待标定"),
        f'<a href="../{r["settings"]}">JSON</a>',
        f"<details><summary>展开</summary>{escape(review)}</details>"
        if review
        else "—",
    ]
    return card, f'<tr data-id="{key}"><td>' + "</td><td>".join(cells) + "</td></tr>"


def write_progress(data):
    previews = images(data)
    groups = {
        r["id"]: r["group"]
        for r in read(DOC / "img/dataset_52/manifest.json")["objects"]
    }
    reference = {r["id"]: r for r in rows(BASE / "simulation.csv")}
    batches = defaultdict(list)
    lines = []
    counts = Counter()
    for r in sorted(
        data, key=lambda v: 0 if v.get("new") else 2 if v["dataset"] == "52" else 1
    ):
        ident = r["id"]
        group = groups.get(ident, "新增仿真资产" if r.get("new") else "新增手机重建")
        card, line = item(r, previews[ident], reference)
        batches[group].append(card)
        lines.append((r, line))
        counts.update(
            [
                "all",
                r["source"],
                r["model"],
                "rated" if r["damage_low_N"] is not None else "pending",
                "base" if r["dataset"] == "52" else "added",
            ]
        )
    gallery = []
    for title, cards in batches.items():
        gallery.append(
            f'<section><h4>{escape(title)} <span>{len(cards)} 件</span></h4><div class="objects-grid">'
        )
        gallery.extend(cards)
        gallery.append("</div></section>")

    def damage_order(pair):
        r = pair[0]
        return (
            (r["damage_low_N"] + r["damage_high_N"])
            if r["damage_low_N"] is not None
            else float("inf")
        )

    filters = {
        "all": "全部",
        "added": "本批新增",
        "base": "原有",
        "phone": "手机重建",
        "simulation": "仿真来源",
        "fem": "FEM 软体",
        "rated": "已建好",
        **({"pending": "待标定"} if counts["pending"] else {}),
    }
    blocks = {
        "summary": f"<h3>{len(data)} 件物体与 XHand 尺寸对照</h3>",
        "filters": "\n".join(
            f'<button data-group="{key}" aria-pressed="{str(key == "all").lower()}">{label} <b>{counts[key]}</b></button>'
            for key, label in filters.items()
        ),
        "gallery": "\n".join(gallery),
        "table": "\n".join(line for _, line in sorted(lines, key=damage_order)),
    }
    page = DOC / "index.html"
    html = page.read_text(encoding="utf-8")
    for key, content in blocks.items():
        start, end = (f"<!-- assets-{key}-{edge} -->" for edge in ("start", "end"))
        if html.count(start) != 1 or html.count(end) != 1:
            raise ValueError(f"进度页标记缺失或重复 {key}")
        html = (
            html[: html.index(start) + len(start)]
            + "\n"
            + content
            + "\n"
            + html[html.index(end) :]
        )
    page.write_text(html, encoding="utf-8")
