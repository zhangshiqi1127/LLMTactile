"""Compact, auditable numerical inputs from existing identification runs. No videos."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FRICTION = [
    "friction_1218_friction_v16",
    "friction_1221_friction_v11",
    "friction_1221_friction_index_v8",
    "friction_1221_friction_index_1_v8",
    "friction_1222_friction_1_v4",
]
PRESS = [
    "press_1218_press_v6",
    "press_joint_1221_press_index_v11",
    "press_1222_press_index_v6",
]


def press_input(row):
    cycles = []
    for c in row["cycles"]:
        if "excluded" in c:
            continue
        x, y = np.asarray(c["xy"]).T
        # First crossings of the monotone loading trace, in 0.25 N steps.
        lo = max(1.0, np.floor(max(y[0], 3 * c["zero_std_N"]) * 4 + 1) / 4)
        forces = np.arange(lo, min(y[-1], 10.0) + 1e-8, 0.25)
        travel = []
        for level in forces:
            k = np.flatnonzero((y[1:] >= level) & (y[:-1] < level))[0]
            travel.append(np.interp(level, y[k : k + 2], x[k : k + 2]))
        cycles.append(
            {
                "dataset": c.get("dataset", "1218_press"),
                "episode": c["episode"],
                "cycle": c["cycle"],
                "role": c["role"],
                "peak_N": float(y.max()),
                "zero_std_N": c["zero_std_N"],
                "clipped_stops": c["clipped_stops"],
                "first_crossing_N_mm": np.round(np.c_[forces, travel], 5).tolist(),
            }
        )
    out = {
        "cycles": cycles,
        "rate_mm_s": row["rate_mm_s"],
        "finger": row["finger"],
        "steps_mm": row["steps_mm"],
    }
    if ind := row.get("indentation"):
        out["fit"] = {
            k: ind[k]
            for k in [
                "load_N",
                "hand_mm",
                "train_mm",
                "test_mm",
                "nu_sensitivity",
                "failed_nu_sensitivity",
                "shell_sensitivity",
                "unit_compliance_mm_N_at_1MPa",
                "without_control_Pa",
                "cycle_travel",
            ]
            if k in ind
        }
        if "curve" in row.get("model", {}):
            out["fit"]["unit_curve_mm_N_per_MPa"] = [
                a[:2] for a in row["model"]["curve"]
            ]
        out["fit"]["source_E_Pa"] = row["summary"]["E_candidate_Pa"]
        out["fit"]["uncorrected_E_Pa"] = row["summary"]["E_no_correction_Pa"]
        out["fit"]["nu_assumed"] = row["nu_assumed"]
    return out


def local_samples(index):
    w = index["window_fit"]
    blocks = []
    for r in w["pairs"]:
        if r["mu"] <= 0 or max(abs(q / r["mu"] - 1) for q in r["shift_mu"]) > 0.2:
            continue
        groups = set(r["groups"])
        values = [r["mu"]]
        for g, v in blocks.copy():
            if g & groups:
                blocks.remove((g, v))
                groups |= g
                values += v
        blocks.append((groups, values))
    return [(sorted(g), np.median(v), None) for g, v in blocks]


def pairs(s, records):
    method = s["method"]
    if "direction_pairs" in s:
        batches = [(s["dataset"], s["episode"])]
    else:
        batches = [
            (x["dataset"], x["episode"])
            for x in s["sources"]
            if not s.get("best_dataset") or x["dataset"] == s["best_dataset"]
        ]
    samples = []
    for ds, ep in batches:
        index = records[ds, ep]
        if method == "local":
            vals = local_samples(index)
        else:
            rows = s.get("direction_pairs", index["reciprocal"])
            if method == "travel":
                rows = index["window_fit"]["travel"]["pairs"]
            vals = [
                ([x["group"]], x["mu"], np.prod(x["loads_N"]) ** 0.5)
                for x in rows
                if not x["reject"]
            ]
        for group, mu, load in vals:
            samples.append(
                {
                    "dataset": ds,
                    "episode": ep,
                    "groups": group,
                    "mu": float(mu),
                    "resultant_N": None if load is None else float(load),
                }
            )
    return samples


def extract(root):
    import contact_records

    reports = {}
    index = {}
    press = {}
    for name in FRICTION + PRESS:
        raw = (root / name / "estimates.json").read_bytes()
        reports[name] = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
        for x in data["results"]:
            if name in FRICTION:
                index[data["dataset"], x["episode"]] = x["channels"]["index"]
            else:
                key = "ph_" + x["name"].lower()
                if key in press:
                    raise ValueError(key)
                press[key] = press_input(x)
    obs = json.loads((HERE / "interaction_candidates.json").read_text())["objects"]
    slide = {}
    for k, o in obs.items():
        s = o["sliding"]
        rows = pairs(s, index)
        if s["adopt"] and (
            len(rows) != s.get("groups_used", s.get("groups"))
            or not np.isclose(np.median([v["mu"] for v in rows]), s["mu_k_candidate"])
        ):
            raise ValueError((k, s["mu_k_candidate"], rows))
        contact_records.directions(rows, s["method"], index)
        slide[k] = rows
    if press.keys() - obs.keys():
        raise ValueError(press.keys() - obs.keys())
    return {
        "plane": contact_records.reference(root, press),
        "sha256": reports,
        "press": press,
        "sliding": slide,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=HERE.parents[1] / "outputs/phone_physics"
    )
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    report = extract(a.root)
    out = HERE / "observations.json"
    if a.check:
        if json.loads(out.read_text()) != report:
            raise ValueError("记录与发布摘要不同")
    else:
        out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    print(
        sum(map(len, report["sliding"].values())),
        "组滑动，",
        sum(len(r["cycles"]) for r in report["press"].values()),
        "轮按压",
    )
