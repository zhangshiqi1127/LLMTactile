"""Compact cycle, contact-position and timing checks. No footage or joint traces exported."""

import hashlib
import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


@cache
def start_pose(ds, episode):
    import pyarrow.parquet as pq

    sys.path.insert(0, str(ROOT))
    from scripts.phone_physics.grip_drive import geometry, transforms

    p = ROOT / "phone_captures/record/press" / ds
    info = json.loads((p / "meta/info.json").read_text())
    ft = info["features"]["observation.state"]["names"]
    cols = [
        ft.index(f"{n}_joint_{j}.pos")
        for n, a in [("arm", 6), ("hand", 12)]
        for j in range(a)
    ]
    path = p / info["data_path"].format(
        episode_index=episode - 1, episode_chunk=(episode - 1) // info["chunks_size"]
    )
    # Same absolute origin as press.kinematics(), including each cycle's motion.
    q = np.asarray(pq.read_table(path, columns=["observation.state"])[0][0].as_py())[
        None, cols
    ]
    parents, layout = geometry()
    T, c = transforms(q, layout[1]["link_name"], parents)
    pts = 1000 * (np.asarray(layout[1]["positions_link_m"]) @ T[0].T + c)
    return pts[pts[:, 2].argmin()], T[0], hashlib.sha256(path.read_bytes()).hexdigest()


def reference(root, press):
    name = "press_1219_press_index_v3"
    blob = (root / name / "estimates.json").read_bytes()
    rec = json.loads(blob)
    table = rec["results"][0]
    stops = [s for s in table["steps"] if s["status"] == "used"]
    f, x = np.array([[s["Fz_N"], s["tip_mm"]] for s in stops]).T
    if not np.all(np.diff(f) > 0) or not f[0] <= 1.5 <= f[-1]:
        raise ValueError("桌面标定载荷不足")
    ref, T, sha = start_pose(rec["dataset"], table["episode"])
    ref[2] -= np.interp(1.5, f, x)
    for row in press.values():
        for cycle in row["cycles"]:
            if (
                row["finger"] != "index"
                or row["rate_mm_s"] != table["summary"]["rate_mm_s"]
            ):
                continue
            start, R, digest = start_pose(cycle["dataset"], cycle["episode"])
            angle = float(np.rad2deg(Rotation.from_matrix(R @ T.T).magnitude()))
            cycle["datum"] = {
                "pose_gap_deg": round(angle, 3),
                "xy_gap_mm": round(float(np.linalg.norm(start[:2] - ref[:2])), 3),
                "initial_clearance_mm": round(float(start[2] - ref[2]), 4),
                "state_sha256": digest,
            }
    return {
        "source": name,
        "report_sha256": hashlib.sha256(blob).hexdigest(),
        "state_sha256": sha,
        "stops_N_mm": np.c_[f, x].tolist(),
        "preload_N": 1.5,
        "loo_mae_mm": table["summary"]["lookup_loo_mae_mm"],
    }


def directions(rows, method, records):
    for row in rows:
        batch = records[row["dataset"], row["episode"]]
        if method == "local":
            fits = [
                a
                for a in batch["window_fit"]["pairs"]
                if set(a["groups"]) <= set(row["groups"])
                and a["mu"] > 0
                and max(abs(v / a["mu"] - 1) for v in a["shift_mu"]) <= 0.2
            ]
            row["lag_mu"] = np.median([a["shift_mu"] for a in fits], axis=0).tolist()
            row["cop_gap_mm"] = float(np.median([a["cop_gap_mm"] for a in fits]))
            continue

        def get(items, groups=row["groups"]):
            return next((x for x in items if [x["group"]] == groups), None)

        travel = get(batch["window_fit"]["travel"]["pairs"])
        regular = get(batch["reciprocal"])
        target = travel if method == "travel" else regular
        if not target or target["reject"] or not np.isclose(target["mu"], row["mu"]):
            raise ValueError((row, "滑动组选择不一致"))
        row["lag_mu"] = target["shift"]
        row["opposing_xy"] = bool(np.dot(*np.asarray(target["forces"])[:, :2]) < 0)
        if travel:
            row["cop_gap_mm"] = travel["cop_gap_mm"]
        if (
            regular
            and travel
            and not regular["reject"]
            and not travel["reject"]
            and travel["min_support"] >= 0.65
        ):
            row["crosscheck"] = [[x["mu"], *x["shift"]] for x in [regular, travel]]
