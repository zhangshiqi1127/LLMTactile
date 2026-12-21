"""A portable, offline audit of the estimates with a scrubber on the source frames."""

import base64
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def preview(result, images, origin, ft, traces, views):
    stream = {}
    for key, arr in traces.items():
        boxes = [
            (np.array(views[key][k]) - origin).tolist()
            for k in ("finger_box", "object_box")
        ]
        stream[key] = {
            "boxes": boxes,
            "values": [
                [round(float(v), 3) if np.isfinite(v) else None for v in row]
                for row in arr
            ],
        }
    urls = []
    for im in images:
        ok, payload = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            raise ValueError("不能生成视频预览")
        urls.append(base64.b64encode(payload).decode())
    return {"time": np.round(ft, 4).tolist(), "traces": stream, "frames": urls}


def render(out, report, media):
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "episode",
                "name",
                "finger",
                "diagnostic_only",
                "n_segments",
                "mu_k_proxy",
                "forward",
                "reverse",
                "median_relative_loo",
                "end_Fz_N",
                "tail_from_s",
                "tail_confirmed",
                "compensated_intervals",
                "status",
                "issues",
                "mu_k",
                "mu_s",
                "clean_passes",
                "loo_pooled_clean",
                "loo_by_direction",
                "matched_pairs",
                "matched_proxy",
                "strict_count",
                "recovered_passes",
                "n_groups",
                "paired_groups",
                "group_proxy",
                "group_loo",
                "group_status",
            ]
        )
        for ex in report["results"]:
            for finger, ch in ex["channels"].items():
                s = ch["summary"]
                writer.writerow(
                    [
                        ex["episode"],
                        ex["name"],
                        finger,
                        True,
                        s["n_passes"],
                        s["mu_k_proxy"],
                        *s["directions"],
                        s.get("loo_error"),
                        s["final_fz_N"],
                        s["zero_audit"]["tail_from_s"],
                        s["zero_audit"]["tail_confirmed"],
                        len(s["zero_audit"]["compensated_s"]),
                        s["status"],
                        "、".join(s["issues"]),
                        None,
                        None,
                        s["direction_test"]["clean_passes"],
                        s["direction_test"]["pooled_error"],
                        s["direction_test"]["direction_error"],
                        s["matched_count"],
                        s["matched_proxy"],
                        s["strict_count"],
                        s["recovered_passes"],
                        s["n_groups"],
                        s["paired_groups"],
                        s["group_proxy"],
                        s["group_loo"],
                        s["group_status"],
                    ]
                )
    with (out / "groups.csv").open("w", encoding="utf-8-sig", newline="") as f:
        keys = [
            "episode",
            "name",
            "finger",
            "group",
            "before_s",
            "first_s",
            "last_s",
            "after_s",
            "compensated",
            "forward",
            "reverse",
            "n_pairs",
            "angle_proxy",
            "loo_prediction",
            "loo_error",
            "status",
        ]
        writer = csv.DictWriter(f, keys, extrasaction="ignore")
        writer.writeheader()
        for ex in report["results"]:
            for finger, ch in ex["channels"].items():
                for group in ch["groups"]:
                    writer.writerow(
                        {
                            "episode": ex["episode"],
                            "name": ex["name"],
                            "finger": finger,
                            "n_pairs": len(group["pairs"]),
                            **group,
                        }
                    )
    data = json.dumps(
        {"report": report, "media": media},
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    html = Path(__file__).with_name("friction.html").read_text()
    (out / "index.html").write_text(html.replace("/*DATA*/", data))
