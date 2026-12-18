"""Direct comparison view, separate from the detailed parameter dashboard."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .records import read, write


def event(z):
    """Start of the first sustained crossing, measured in frame indices."""
    a = np.asarray(z, float)
    if len(a) < 4:
        return None
    idx = np.flatnonzero(np.convolve(a > 10, np.ones(4), mode="valid") == 4)
    return int(idx[0]) if len(idx) else None


def last_pair(forces):
    """End of the last sustained loaded interval. This is not a slip detector."""
    both = np.min(np.asarray(forces), axis=1) >= 0.2
    if len(both) < 3:
        return None
    idx = np.flatnonzero(np.convolve(both, np.ones(3), mode="valid") == 3)
    return int(idx[-1] + 2) if len(idx) else None


def summarize(c, results, modes):
    z = np.asarray(c["observed"], float)
    measured = np.asarray(c["loaded"])
    valid = np.isfinite(z)
    if not valid.any():
        raise ValueError("没有可评分的真机帧")
    item = {k: c[k] for k in ("start", "time", "observed", "part", "group")}
    item.update(
        real_event=event(z),
        high=int(np.nanargmax(z)),
        last=last_pair(measured),
        peak_force=float(measured.max()),
        sat=c["saturation_fraction"],
        valid=int(valid.sum()),
        modes={},
    )
    # Keep translations separate from independent demonstrations and center metrics.
    if c.get("pose"):
        item["pose"] = c["pose"]
    shifts = []
    for r in results:
        if r["kind"] == "governed":
            h = np.where(valid, r["native"]["z_mm"], np.nan)
            shifts.append(
                {
                    "xy_mm": r["shift"],
                    "peak_mm": float(np.nanmax(h)),
                    "lifted": event(h) is not None,
                }
            )
        if r["kind"] not in modes or r["shift"] != [0, 0]:
            continue
        v = r["native"]
        est = np.array(v["z_mm"])
        h = np.where(valid, est, np.nan)
        item["modes"][r["kind"]] = {
            "tile": modes.index(r["kind"]) + 1,
            "z": est.tolist(),
            "event": event(h),
            "peak": float(np.nanmax(h)),
            "last": last_pair(v["forces"]),
            "mae": v["mae_mm"],
            "peak_force": v["peak_N"],
            "worst": int(np.nanargmax(np.abs(h - z))),
            "mu": r["mu"],
            "E": r["E_Pa"],
            "slide": v.get("sliding_mm"),
            "response": r.get("config", [])[17:19],
        }
    if shifts:
        item["initial_positions"] = shifts
    return item


def build_compare(out, *, movie=False):
    manifest = read(out / "media/manifest.json")
    views = manifest["records"]
    clips = []
    for ref in read(out / "runs.json")["runs"]:
        o = read(out / ref["file"])
        for i, c in enumerate(o["clips"]):
            videos = {
                row["cam"]: {
                    key: row[key] for key in ["src", "rate", "offset_px", "center_px"]
                }
                for row in views
                if row["clip"] == i
                and row["name"] == o["name"]
                and row["frames"] == len(c["time"])
            }
            if not videos:
                raise ValueError(f"{o['name']} 缺少同步录像")
            card = summarize(
                c, [r for r in o["trials"] if r["clip"] == i], manifest["modes"]
            )
            clips.append(dict(card, name=o["name"], split=o["split"], views=videos))
    if movie:
        from .contact_movie import export

        export(out, clips, manifest["size"])
    data = {
        "review": read(out / "review.json")["objects"]
        if (out / "review.json").exists()
        else None,
        "clips": clips,
        "size": manifest["size"],
        "quicklook": (out / "compare.mp4").exists(),
    }
    from .pose_check import sheet

    sheet(out, data)
    write(out / "comparison.json", data)
    raw = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    page = Path(__file__).with_name("contact_compare.html").read_text(encoding="utf8")
    with tempfile.NamedTemporaryFile(
        dir=out, mode="w", encoding="utf8", delete=False
    ) as f:
        f.write(page.replace("__DATA__", raw))
    os.replace(f.name, out / "index.html")
