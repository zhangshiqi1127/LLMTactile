"""Portable event browser. Rebuild with python -m scripts.phone_physics.joint_report DIR."""

import csv
import json
from pathlib import Path
from .records import read
from .assets import digest


def render(out):
    summary = read(out / "summary.json")
    keys = [
        "id",
        "kind",
        "part",
        "group",
        "finger",
        "frames",
        "status",
        "normal_N",
        "shear_N",
        "ratio",
        "pressure_tv",
        "xy_change",
        "cop_mm",
        "normal_fraction",
        "relative_mm",
        "stereo_error_px",
        "timing",
        "stable",
        "followed_by_slide",
        "sigma_mm",
        "strain",
        "noise",
        "reject",
    ]
    with (out / "events.csv").open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.DictWriter(file, keys, extrasaction="ignore")
        w.writeheader()
        for r in summary["objects"]:
            path = out / "objects" / (r["name"] + ".json")
            if digest(path) != r["sha256"]:
                raise ValueError("结果已被修改")
            ev = read(path)["events"]
            w.writerows(ev)
            r["examples"] = [x for x in ev if x.get("images")]
    template = Path(__file__).with_name("joint.html")
    payload = json.dumps(
        summary, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (out / "index.html").write_text(
        template.read_text(encoding="utf8").replace("/*RESULTS*/", payload),
        encoding="utf8",
    )


if __name__ == "__main__":
    import sys

    render(Path(sys.argv[1]))
