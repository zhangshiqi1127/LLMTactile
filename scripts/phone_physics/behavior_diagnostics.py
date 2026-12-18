"""Post-hoc controlled substitutions on frozen behavior runs. Never chooses a model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

from .assets import digest
from .behavior import snapshot
from .behavior_data import ledger, pixel_tracks
from .behavior_model import command, measure, target
from .behavior_search import by_group, cost
from .behavior_step import curves
from .contact_fit import lifted, segments, z_mm
from .hand_response import records
from .records import RESULTS, ROOT, read, write


def variants(r, p):
    a, b = r["params"]["prior"], r["params"]["robust"]
    old = p["estimated"]
    if p["prior"]["nu"] != old["nu"]:
        raise ValueError("该诊断需要相同的泊松比")
    return dict(
        prior=a,
        mu_only=dict(a, mu=b["mu"]),
        E_only=dict(a, E_Pa=b["E_Pa"]),
        robust=b,
        existing=dict(mu=old["friction"], E_Pa=old["E_Pa"]),
    )


def run_one(job):
    out, r = job
    cv2.setNumThreads(1)
    name = r["name"]
    folder = RESULTS / r["directory"]
    file = out / "objects" / (name + ".json")
    if (
        digest(file) != r["sha256"]
        or digest(folder / "physics.json") != r["source"]
        or digest(out / "fits" / file.name) != r["fit_sha256"]
    ):
        raise ValueError("原始结果已改变")
    model = read(out / "calibration.json")
    p = read(folder / "physics.json")
    replay = read(folder / "replay.json")
    ledger(p, replay)
    ref = read(file)["clips"]
    params = variants(r, p)
    clips, inputs, trials, indices = [], [], [], {}
    prior = dict(p["prior"], mass_kg=r["mass_kg"])
    for rec in records(folder, p):
        seq = [
            c
            for c in segments(rec, replay, model, p["geometry"])
            if c.meta["part"] == "check"
        ]
        for j, c in enumerate(seq):
            prev = ref[len(clips) + j]
            if (
                c.meta["start"] != prev["start"]
                or c.meta["group"] != prev["group"]
                or c.time.tolist() != prev["time"]
            ):
                raise ValueError("未能复现留出片段")
            c.pose = prev["pose"]
        for c, views in zip(seq, pixel_tracks(seq, rec), strict=True):
            i = len(clips)
            clips.append(c)
            cmd = command(c, prior, model)
            cmd.cfg[5] = r["step_s"]
            inputs.append((cmd, target(c, rec, views)))
            for m in params.values():
                key = i, m["mu"], m["E_Pa"]
                if key in indices:
                    continue
                indices[key] = len(trials)
                trials.append(
                    dict(
                        clip=i,
                        config=cmd.settings(m),
                        drive="governed",
                        effort_N=cmd.limit,
                    )
                )
    if len(clips) != len(ref):
        raise ValueError("片段缺失")
    ys = curves(folder / "smoke.obj", r["mass_kg"], clips, trials)
    result = {}
    for k, m in params.items():
        rows, events = [], []
        for i, (cmd, obs) in enumerate(inputs):
            j = indices[i, m["mu"], m["E_Pa"]]
            y = ys[j]
            metrics = measure(cmd, obs, y, trials[j]["config"])
            if k in ("prior", "robust"):
                for key, v in ref[i]["results"][k]["metrics"].items():
                    if v is not None and not np.isclose(
                        v, metrics[key], rtol=1e-5, atol=1e-5
                    ):
                        raise ValueError(
                            f"{name} {k} {key} 无法复现 {v} / {metrics[key]}"
                        )
            rows.append((ref[i]["group"], metrics))
            z = np.where(np.isfinite(obs.z), z_mm(y), np.nan)
            events.append(
                dict(
                    start=ref[i]["start"],
                    observed_lift=lifted(obs.z),
                    predicted_lift=lifted(z),
                    peak_mm=float(np.nanmax(z)),
                    observed_peak_mm=float(np.nanmax(obs.z)),
                )
            )
        s = by_group(rows)
        result[k] = dict(params=m, metrics=s, cost=cost(s), events=events)
    print(
        name,
        "高度误差",
        *[round(x["metrics"]["height_mm"], 2) for x in result.values()],
        flush=True,
    )
    return name, result


def run(out, jobs):
    proto = read(out / "protocol.json")
    if (
        proto["code"] != snapshot()
        or not proto["engine"].startswith("Genesis")
        or digest(out / "calibration.json") != proto["calibration"]
    ):
        raise ValueError("需要同源的 Genesis 回放")
    inputs = dict(proto["inputs"])
    if (out / "validation.json").is_file():
        inputs.update(read(out / "validation.json")["inputs"])
    if any(digest(ROOT / k) != v for k, v in inputs.items()):
        raise ValueError("源输入变化")
    sha = digest(out / "summary.json")
    todo = [(out, r) for r in read(out / "summary.json")["objects"] if not r["skip"]]
    if any("step_s" not in r for _, r in todo):
        raise ValueError("需要包含步长的回放记录")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = dict(pool.map(run_one, todo[::-1]))
    if sha != digest(out / "summary.json"):
        raise ValueError("原始结果变化")
    write(
        out / "diagnostics.json",
        dict(
            source=sha,
            code=digest(Path(__file__)),
            posthoc=True,
            use_for_selection=False,
            objects=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.dir, args.jobs)
