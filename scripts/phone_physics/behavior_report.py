"""Offline, read-only comparison of real and predicted interactions."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from .assets import digest
from .behavior_search import KINDS, SCALE, cost
from .contact_fit import lifted
from .grip_drive import geometry
from .records import RESULTS, ROOT, read, write


def asset(r):
    src = RESULTS / r["directory"] / "physics.json"
    if digest(src) != r["source"]:
        raise ValueError("基础物理资产已变化")
    p = read(src)
    mesh = ROOT / r["asset"]
    if digest(mesh) != p["geometry"]["sha256"]:
        raise ValueError("网格已变化")
    files = {"surface": r["asset"]}
    for key, pattern in (("mesh", "*.obj"), ("glb", "*.glb"), ("texture", "skin.png")):
        path = next(iter(sorted(mesh.parent.glob(pattern))), None)
        if path:
            files[key] = path.relative_to(ROOT).as_posix()
    item = dict(
        name=r["name"],
        files=files,
        source=src.relative_to(ROOT).as_posix(),
        source_sha256=r["source"],
        existing=p["estimated"],
        baseline=r["material"],
        diagnostic_candidate=None,
        recommendation=None,
        reasons=[r["skip"]],
    )
    if not r["skip"]:
        cand = r["params"]["robust"]
        item.update(
            diagnostic_candidate=cand,
            reasons=r["decision"]["reasons"],
            recommendation=cand if r["decision"]["recommend"] else None,
        )
    return item


def display_clip(c):
    seen = np.array(c["z"], float)
    c["lift"] = lifted(seen)
    for k in list(c["results"]):
        if k not in ("prior", "robust"):
            del c["results"][k]
            continue
        a = c["results"][k]
        a["lift"] = lifted(np.where(np.isfinite(seen), a["z"], np.nan))
        for field in ("xyz_m", "wxyz", "fast"):
            del a[field]
    return c


def report(out):
    data = read(out / "summary.json")
    proto = read(out / "protocol.json")
    if proto["scales"] != SCALE:
        raise ValueError("评分版本已变更")
    rows = data["objects"]
    assets = [asset(r) for r in rows]
    data["layout"] = [
        (1000 * np.array(a["positions_link_m"]) @ a["sensor_to_link_rotation"])[:, :2]
        .round(3)
        .tolist()
        for a in geometry()[1][:2]
    ]
    data["media"] = read(out / "media.json") if (out / "media.json").is_file() else []
    media_sources = {r["name"]: r["sha256"] for r in rows if not r["skip"]}
    for m in data["media"]:
        if (
            m["source"] != media_sources[m["name"]]
            or digest(out / m["path"]) != m["sha256"]
        ):
            raise ValueError("对比视频或来源轨迹变化")
    if (out / "diagnostics.json").exists():
        diag = read(out / "diagnostics.json")
        if diag["source"] != digest(out / "summary.json") or diag["use_for_selection"]:
            raise ValueError("诊断与主结果不一致")
        data["diagnostics"] = diag["objects"]
    data["run"] = out.name
    lines = []
    for r in rows:
        if r["skip"]:
            continue
        name = r["name"]
        path = out / "objects" / (name + ".json")
        if (
            digest(path) != r["sha256"]
            or digest(out / "fits" / path.name) != r["fit_sha256"]
        ):
            raise ValueError("冻结候选或轨迹已变化")
        r["clips"] = [display_clip(c) for c in read(path)["clips"]]
        r["costs"] = {k: cost(r["scores"][k]) for k in KINDS}
        r["folds"] = [
            None if f.get("unstable") else [cost(f["prior"]), cost(f["robust"])]
            for f in r.get("internal_checks", [])
        ]
        for k in KINDS:
            lines.append(
                [
                    name,
                    r["split"],
                    r["train"],
                    r["check"],
                    k,
                    *[r["params"][k][i] for i in ("mu", "E_Pa")],
                    r["costs"][k],
                    *[r["scores"][k][i] for i in SCALE],
                    k == "robust" and r["decision"]["recommend"],
                ]
            )
    with (out / "scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "object",
                "split",
                "fit_groups",
                "check_groups",
                "variant",
                "mu",
                "E_Pa",
                "loss",
                *SCALE,
                "recommend",
            ]
        )
        w.writerows(lines)
    write(
        out / "assets.json",
        dict(paths_relative_to="repository", writeback=False, objects=assets),
    )
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("behavior.html").read_text()
    (out / "index.html").write_text(template.replace("__PAYLOAD__", payload))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
