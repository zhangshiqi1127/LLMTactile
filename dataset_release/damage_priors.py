"""百件目录中新增的单接触区域损伤情景。仅供仿真，不是实测载荷。"""

import csv
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "100/damage_priors.csv"


def load(path=SOURCE):
    with (BASE / "52/simulation.csv").open(encoding="utf-8-sig") as f:
        refs = {r["id"]: r for r in csv.DictReader(f)}
    split = json.loads((BASE.parent / "docs/dataset_phone15_split.json").read_text())
    heldout = {r["dataset_id"] for r in split["test"]}
    reviews = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = r["id"]
            lo, hi = float(r["damage_low_N"]), float(r["damage_high_N"])
            donors = r["reference_ids"].split("|")
            if (
                not key
                or key in reviews
                or key in refs
                or None in r
                or not (0 < lo < hi and math.isfinite(hi))
                or not set(donors) <= refs.keys() - heldout
                or not all(r.get(k, "").strip() for k in ("name", "criterion", "notes"))
            ):
                raise ValueError(f"{key} 损伤区间、编号或参考来源有误")
            reviews[key] = {
                "name": r["name"],
                "range_N": [lo, hi],
                "criterion": r["criterion"],
                "basis": "scenario",
                "measured": False,
                "source": "dataset_release/100/damage_priors.csv",
                "reference_ids": donors,
                "notes": r["notes"],
            }
    return reviews


def assign(ident, review):
    """只更新整件物体的接触阈值，不替代各区域标定或 FEM 形变判据。"""
    current = ident.get("damage_review", {})
    if ident.get("damage_force_N") is not None and (
        current.get("source") != review["source"]
        or current.get("measured") is not False
    ):
        raise ValueError(f"{review['name']} 已有独立损伤数据，请保留原标定")
    ident["damage_force_N"] = review["range_N"]
    ident["damage_review"] = review


def columns(ident):
    limits = ident.get("damage_force_N")
    review = ident.get("damage_review", {})
    return {
        "damage_low_N": limits[0] if limits else None,
        "damage_high_N": limits[1] if limits else None,
        "damage_criterion": review.get("criterion"),
        "damage_basis": review.get("basis", "previous_specimen" if limits else None),
    }
