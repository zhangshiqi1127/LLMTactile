"""Recreate joint kinematics and check cached native poses against released curves."""

import sys
from pathlib import Path

import numpy as np

from .assets import digest
from .contact import native_curves
from .contact_fit import segments, z_mm
from .hand_response import records
from .records import read


def tracks(out, ref):
    file = out / ref["file"]
    if digest(file) != ref["sha256"]:
        raise ValueError(f"回放结果变化 {file}")
    item = read(file)
    src = out.parent / item["directory"]
    model = read(out / "calibration.json")
    p = read(src / "physics.json")
    replay = read(src / "replay.json")
    signals = list(records(src, p))
    clips = [c for s in signals for c in segments(s, replay, model, p["geometry"])]
    for c, meta in zip(clips, item["clips"], strict=True):
        if any(
            c.meta[k] != meta[k] for k in ["group", "start", "stop", "pair"]
        ) or not np.allclose(c.time, meta["time"]):
            raise ValueError("原片段索引或时间发生变化")
        c.pose = meta.get("pose")
    if model.get("drive"):
        from .drive_search import prior_config
        from .grip_drive import attach

        for c in clips:
            attach(c, prior_config(p, c, model["pad"])[3], model["drive"])
    trials = item["trials"]
    if "rotation_wxyz" not in trials[0]["native"]:
        # Older runs stored only translations. Replay the same inputs and reject
        # even visually plausible reconstructions if their measured paths differ.
        cache = out / "media" / f"{file.stem}_{ref['sha256'][:16]}.npz"
        if not cache.exists():
            curves = native_curves(src / "smoke.obj", item["mass_kg"], clips, trials)
            for trial, t in zip(trials, curves, strict=True):
                saved = trial["native"]
                for x, y in (
                    (z_mm(t), saved["z_mm"]),
                    ((t[:, :2] - t[0, :2]) * 1000, saved["xy_mm"]),
                    (t[:, 3:5], saved["forces"]),
                ):
                    if not np.allclose(x, y, atol=0.001, rtol=0):
                        raise ValueError(f"{item['name']} 原曲线和复算不符，停止合成")
            cache.parent.mkdir(exist_ok=True)
            np.savez_compressed(cache, *curves)
        with np.load(cache) as data:
            for i, trial in enumerate(trials):
                trial["native"]["rotation_wxyz"] = data[f"arr_{i}"][:, 5:]
    return item, p, signals, clips


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    for ref in read(out / "runs.json")["runs"]:
        print(ref["name"], flush=True)
        tracks(out, ref)
