"""Portable, offline replay inspection and equal-object comparisons."""

import csv
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .records import read, write
from .replay import shared_model, transfer


def render(out, items, link):
    data = json.dumps(
        items, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("replay.html").read_text()
    (out / "replay.html").write_text(
        template.replace("__LINKS__", link).replace("__DATA__", data)
    )


def single(out, r):
    render(
        out,
        [r | {"media": read(out / "frames.json"), "review": "index.html"}],
        '<a href="replay.json">轨迹 JSON</a>',
    )


def scores(r, key):
    d = r[key]
    row = {
        "name": r["name"],
        "split": r["split"],
        "backend": key,
        "clips": len(r["clips"]),
        "usable": sum(c["skip"] is None for c in r["clips"]),
        "fit_groups": d["fit_groups"],
        "check_groups": d["check_groups"],
        "base_mu": d["baseline_mu"],
        "candidate_mu": d["trial"],
        "near_low": (d["near_mm1"] or [None])[0],
        "near_high": (d["near_mm1"] or [None])[-1],
        "transfer_mu": d.get("transfer", {}).get("trial"),
        "status": d["status"],
        "verdict": d["verdict"],
    }
    for part in ("fit", "check"):
        for method in ("base", "trial", "transfer", "stick", "floor"):
            k = method + "_mm"
            row[part + "_" + k] = (d[part] or {}).get(k)
    return row


def report(out, jobs):
    folders = [out.parent / j["directory"] for j in jobs if j.get("directory")]
    data = []
    for folder in folders:
        if (
            not (folder / "replay.json").exists()
            or not (folder / "frames.json").exists()
        ):
            continue
        r = read(folder / "replay.json")
        r["review"] = quote(os.path.relpath(folder / "index.html", out))
        r["media"] = read(folder / "frames.json")
        data.append(r)
    if not data:
        return False
    rows = []
    for r in data:
        if r["split"] == "fit":
            transfer(
                r,
                shared_model(
                    [
                        other
                        for other in data
                        if other["split"] == "fit" and other["name"] != r["name"]
                    ]
                ),
            )
        rows.extend(scores(r, key) for key in ["genesis", "fast"] if key in r)
    metrics = {}
    for key in ("genesis", "fast"):
        matched = [
            x
            for x in rows
            if x["backend"] == key
            and x["split"] == "fit"
            and x["check_trial_mm"] is not None
        ]
        if not matched:
            continue
        metrics[key] = {"objects": [x["name"] for x in matched]}
        for method in ["base", "trial", "transfer", "stick", "floor"]:
            k = "check_" + method + "_mm"
            if all(row[k] is not None for row in matched):
                metrics[key][k] = float(np.mean([row[k] for row in matched]))
    write(out / "replay.json", {"matched": metrics, "rows": rows})
    with (out / "replay.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            if r["name"].startswith(("=", "+", "-", "@")):
                r["name"] = "'" + r["name"]
            w.writerow(r)
    render(
        out,
        data,
        '<a href="index.html">参数总览</a><a href="replay.csv">对比 CSV</a><a href="replay.json">指标 JSON</a>',
    )
    return True
