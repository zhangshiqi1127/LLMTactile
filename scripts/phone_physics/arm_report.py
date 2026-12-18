"""Summarize full-robot sensitivity runs alongside the recorded object displacement."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .assets import digest
from .records import read


def build(folder):
    rows = []
    experiments = []
    reference = None
    for filename in sorted(folder.glob("*.json")):
        run = read(filename)
        if reference is None:
            reference = run["source"]
        if run["source"] != reference or Path(reference).name != reference:
            raise ValueError("每个目录只比较一件物体的同一版记录")
        source = folder.parents[1] / reference
        for name in ("smoke.obj", "physics.json", "replay.json"):
            if digest(source / name) != run["hashes"][name]:
                raise ValueError("网格或真实记录已更改")
        records = read(source / "replay.json")["clips"]
        for result, clip in zip(run["clips"], records, strict=True):
            if result["start"] != clip["start"] or result["group"] != clip["group"]:
                raise ValueError("回放记录不匹配")
            n = clip["stop"]
            for trial in result["trials"]:
                track = np.asarray(trial["delta_mm"])
                if track.shape != (n, 3) or not np.isfinite(track).all():
                    raise ValueError("轨迹无效")
                xy = np.linalg.norm(track[:, :2], axis=1)
                y = clip["obs"][:n]
                if (
                    not clip["skip"]
                    and abs(
                        np.nanmean(abs(track[:, 2] - np.asarray(y, float)))
                        - trial["mae_mm"]
                    )
                    > 0.001
                ):
                    raise ValueError("评分不一致")
                rows.append(
                    {
                        "source": reference,
                        "file": filename.name,
                        "drive": run["drive"],
                        "patch_mm": run["patch_mm"],
                        "stable": run["stable"],
                        "group": json.dumps(result["group"]),
                        "start": clip["start"],
                        "partition": clip["part"],
                        "mu": trial["mu"],
                        "dx_mm": trial["offset_mm"][0],
                        "dy_mm": trial["offset_mm"][1],
                        "mae_mm": trial["mae_mm"],
                        "max_xy_mm": float(max(xy)),
                        "max_z_mm": float(track[:, 2].max()),
                    }
                )
        experiments.append(run | {"file": filename.name})
    if not rows:
        raise ValueError("未找到整手回放")
    with (folder / "trials.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    aggregate = defaultdict(list)
    for row in rows:
        if row["mae_mm"] is not None:
            aggregate[row["file"], row["mu"]].append(row)
    summary = []
    for (file, mu), values in aggregate.items():
        result = {"file": file, "mu": mu}
        for part in ("fit", "check"):
            groups = defaultdict(list)
            for row in values:
                if row["partition"] == part:
                    groups[row["group"]].append(row["mae_mm"])
            result[part] = (
                float(np.mean([np.mean(x) for x in groups.values()]))
                if groups
                else None
            )
        result["max_xy"] = float(np.median([r["max_xy_mm"] for r in values]))
        summary.append(result)
    data = {
        "runs": experiments,
        "summary": summary,
        "source": reference,
        "clips": [
            {k: r[k] for k in ["start", "t", "stop", "obs", "part", "skip"]}
            for r in records
        ],
    }
    html = Path(__file__).with_name("arm.html").read_text()
    (folder / "index.html").write_text(
        html.replace(
            "__DATA__",
            json.dumps(
                data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).replace("<", "\\u003c"),
        )
    )
    return summary


if __name__ == "__main__":
    print(build(Path(sys.argv[1]).resolve()))
