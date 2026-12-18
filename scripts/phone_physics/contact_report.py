"""Rebuild the comparison from cached trajectories, without running a simulation."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .assets import digest
from .records import read, write


def aggregate(item, engine):
    by_kind = defaultdict(list)
    for i, c in enumerate(item["clips"]):
        if c["old"]:
            by_kind["old"].append((c, c["old"], None))
        for r in item["trials"]:
            if r["clip"] != i:
                continue
            if r["kind"] == "governed":
                by_kind["drive_sensitivity"].append((c, r[engine], r))
            if r["kind"] == "joint":
                by_kind["sensitivity"].append((c, r[engine], r))
            if r["shift"] == [0, 0]:
                by_kind[r["kind"]].append((c, r[engine], r))
    rows = []
    for k, all_data in by_kind.items():
        for part in ["fit", "check"]:
            data = [x for x in all_data if x[0]["part"] == part]
            if not data:
                continue
            groups = defaultdict(list)
            for c, v, r in data:
                groups[tuple(c["group"])].append(v)

            def avg(key, groups=groups):
                avgs = []
                for curves in groups.values():
                    a = [v[key] for v in curves if v.get(key) is not None]
                    if a:
                        avgs.append(np.mean(a))
                return float(np.mean(avgs)) if avgs else None

            drifts = [
                r["solver_delta_mm"] for c, v, r in data if r and engine == "native"
            ]
            rows.append(
                {
                    "name": item["name"],
                    "split": item["split"],
                    "engine": "v3_native" if k == "old" else engine,
                    "kind": k,
                    "part": part,
                    "groups": len(groups),
                    "trials": len(data),
                    "observed": sum(c["observed_lift"] for c, v, r in data),
                    "hits": sum(v["lifted"] and c["observed_lift"] for c, v, r in data),
                    "false_lifts": sum(
                        v["lifted"] and not c["observed_lift"] for c, v, r in data
                    ),
                    "mae_mm": avg("mae_mm"),
                    "load_log_mae": avg("load_log_mae"),
                    "max_error_mm": max(v["mae_mm"] for c, v, r in data),
                    "max_solver_delta_mm": max(drifts, default=None),
                }
            )
    return rows


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)


def build(out):
    suite = read(out / "runs.json")
    lock = read(out / "freeze.json")
    if digest(out / "calibration.json") != lock["calibration"]:
        raise ValueError("指腹标定文件变化")
    cal = read(out / "calibration.json")
    objects = []
    summary = []
    details = []
    engines = ["native", "fast"] if lock["native"] else ["fast"]
    for ref in suite["runs"]:
        file = out / ref["file"]
        if digest(file) != ref["sha256"]:
            raise ValueError(f"轨迹文件变化 {file}")
        item = read(file)
        src = out.parent / item["directory"]
        f = read(src / "frames.json")

        def key(c):
            return tuple(c["group"]), c["start"]

        images = {
            key(c): v
            for c, v in zip(read(src / "replay.json")["clips"], f, strict=True)
        }
        for c in item["clips"]:
            c["media"] = images[key(c)][: c["stop"]]
            assert len(c["media"]) == len(c["time"])
        item["file"] = ref["file"]
        item["link"] = "../" + quote(item["directory"]) + "/replay.html"
        item["metrics"] = {e: aggregate(item, e) for e in engines}
        for e in engines:
            summary.extend(
                row
                for row in item["metrics"][e]
                if row["kind"] != "old" or e == engines[0]
            )
            for r in item["trials"]:
                c = item["clips"][r["clip"]]
                details.append(
                    dict(
                        name=item["name"],
                        split=item["split"],
                        engine=e,
                        part=c["part"],
                        group=str(c["group"]),
                        start=c["start"],
                        kind=r["kind"],
                        mu=r["mu"],
                        E_Pa=r["E_Pa"],
                        gap_error_mm=r.get("gap_error_mm"),
                        grip_joint_mae_rad=r.get("grip_joint_mae_rad"),
                        dx_mm=r["shift"][0],
                        dy_mm=r["shift"][1],
                        observed_lift=c["observed_lift"],
                        observed_peak_mm=max(x for x in c["observed"] if x is not None),
                        **{k: v for k, v in r[e].items() if not isinstance(v, list)},
                    )
                )
        objects.append(item)
    if lock.get("acceptance"):
        from .drive_review import review

        review(out, lock, objects, engines[0])
    table(out / "summary.csv", summary)
    table(out / "trials.csv", details)
    table(out / "joints.csv", suite["joints"])
    write(out / "metrics.json", summary)
    page = Path(__file__).with_name("contact.html").read_text()
    payload = json.dumps(
        {
            "objects": objects,
            "cal": cal,
            "joints": suite["joints"],
            "shared": lock["shared"],
            "batch": lock["batch"],
            "engines": engines,
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    detail = page.replace("__DATA__", payload.replace("<", r"\u003c"))
    if lock["native"]:
        from .contact_compare import build_compare
        from .contact_media import render

        (out / "details.html").write_text(
            detail.replace(
                "<main>", '<main><a href="index.html">← 真机与仿真并排回放</a>', 1
            ),
            encoding="utf8",
        )
        try:
            render(out)
            build_compare(out, movie=True)
            return
        except (ImportError, RuntimeError, ValueError, OSError, KeyError) as exc:
            print(f"并排视频未生成，保留轨迹详情页。{exc}", file=sys.stderr)
            if (out / "index.html").exists() and (out / "comparison.json").exists():
                return
    (out / "index.html").write_text(detail, encoding="utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
