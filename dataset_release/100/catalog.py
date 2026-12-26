"""100 件目录的增量。保留旧版 ID 与训练、评价划分。"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "52"
PHONE = HERE.parent / "phone_1225"
INDEX = HERE / "sources.json"
REV = "9a2b7fd82e05dea1db0a3d234f93b76cef29319e"
SS = "https://huggingface.co/datasets/3dailab/SimSure-100K/resolve/" + REV + "/"
SQ = "https://cave.cs.columbia.edu/old/databases/squash/"
YCB = "https://ycb-benchmarks.s3.amazonaws.com/data/google/"
# Source instance, label, characteristic, viewing azimuth.
SELECT = {
    "ss_tape_measure": ("1097", "伸缩卷尺", "卷尺盒偏心，避开伸出的尺带", 200),
    "ss_pencil_sharpener": ("633", "手摇卷笔器", "夹两侧壁，避开摇柄", 110),
    "ss_film_camera": ("379", "胶片相机", "机身扁长，镜头凸出", 200),
    "ss_alarm_clock": ("408", "双铃闹钟", "夹表壳，提梁和底脚影响进手", 200),
    "ss_salt_shaker": ("1024", "撒盐瓶", "上窄下宽，顶部有金属盖", 20),
    "ss_burr_puzzle": ("663", "鲁班锁", "夹交叉木条，凹槽可供手指嵌入", 20),
    "ycb_rubiks_cube": ("077_rubiks_cube", "三阶魔方", "硬质方块，平面与棱角", 295),
    "ycb_foam_brick": ("061_foam_brick", "泡沫砖", "同量级方块，低质量和可压缩性", 310),
    "sq_star_fruit": ("star-fruit-1", "杨桃", "纵棱之间有沟槽，摩擦低", 290),
    "sq_artichoke": ("artichoke-1", "洋蓟", "多层苞片，末端有细柄", 295),
    "sq_avocado": ("avocado-1", "牛油果", "粗糙表皮，椭圆曲面", 305),
    "sq_mango": ("mango-1", "芒果", "弯曲侧面，两端不对称", 305),
    "sq_white_potato": ("white-potato-4", "白土豆", "凹凸表面和不规则截面", 305),
    "sq_onion": ("onion-2", "洋葱", "近球形，局部尖端", 305),
    "sq_turnip": ("turnip-1", "芜菁", "扁球根，侧面容易滚动", 305),
}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(v, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parameters(key, volume, ss_mass=None):
    raw = SELECT[key][0]
    old = {r["id"]: r for r in rows(BASE / "simulation.csv")}
    phones = {r["name"]: r for r in read(PHONE / "manifest.json")["objects"]}
    model = "rigid"
    E = nu = None
    evidence = {}
    if key.startswith("sq_"):
        row = next(
            r
            for r in rows(ROOT / "docs/squash_class_properties_v1.csv")
            if r["class_name"] == raw[:-2].replace("-", " ")
        )
        mass = volume * float(row["apparent_density_kg_m3"])
        E = float(row["E_kPa"]) * 1000
        model = "fem"
        mu = float(row["mu_amontons"])
        kind = "Squash_class_GelSight"
        # Select reference values separately from the measured Squash class summaries.
        nu, ref = {
            "sq_white_potato": (0.45, "potato"),
            "sq_turnip": (0.45, "potato_proxy"),
            "sq_artichoke": (0.295, "onion_proxy"),
            "sq_onion": (0.295, "onion_midpoint"),
            "sq_avocado": (0.33, "avocado"),
        }.get(key, (0.33, "avocado_proxy"))
        evidence.update(
            nu_kind=ref,
            E_kind="Squash_class",
            class_name=row["class_name"],
            E_p05_p95_Pa=[float(row[k]) * 1000 for k in ["E_p05_kPa", "E_p95_kPa"]],
            class_density_kg_m3=float(row["apparent_density_kg_m3"]),
            mass_method="class_density_times_closed_volume",
            class_mass_p05_p95_g=[float(row[k]) for k in ["mass_p05_g", "mass_p95_g"]],
        )
        lo, hi = evidence["class_mass_p05_p95_g"]
        evidence["within_class_mass_p05_p95"] = lo <= mass * 1000 <= hi
    elif key == "ycb_foam_brick":
        mass = 0.028
        mu = 0.6
        kind = "PRL_foam_brick_MJCF"
        model = "fem"
        nu = 0.45
        E = 4 * (0.12 + 0.03) * 1e6 * (1 + nu)
        evidence.update(
            mass_method="YCB_object_list",
            nu_kind="EVA_proxy",
            E_kind="EVA_Mooney_Rivlin_small_strain",
        )
    else:
        mass = ss_mass
        if key == "ycb_rubiks_cube":
            mass = 0.089
            evidence.update(mass_method="Cuboss_original_57mm_proxy")
        if key in ("ss_burr_puzzle", "ss_film_camera"):
            asset = "new_19" if key == "ss_burr_puzzle" else "new_22"
            mu = float(old[asset]["mu_used"])
            kind = "wood_reference_proxy" if asset == "new_19" else "metal_index_proxy"
            evidence.update(mu_objects={asset: mu})
        else:
            # Median of the repeat index-slide observations on selected plastic housings.
            vals = {
                k: phones[k]["mu_used"]
                for k in ["mouse", "glue_stick", "stapler", "charger", "soapbox"]
            }
            assert all(
                phones[k]["mu_quality"] == "repeat"
                and phones[k]["mu_kind"] == "index_sliding"
                for k in vals
            )
            mu = sorted(vals.values())[2]
            kind = "plastic_index_proxy"
            evidence.update(mu_objects=vals)
    return {"mass_kg": mass, "model": model, "friction": mu, "E_Pa": E, "nu": nu}, dict(
        mu_kind=kind, **evidence
    )
