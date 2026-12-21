"""Self-contained press report and numerical exports."""

import csv
import json
from pathlib import Path


def render(out, report, media):
    fields = [
        "name",
        "episode",
        "mass_g",
        "density_kg_m3",
        "k_arm_N_mm",
        "k_tip_N_mm",
        "peak_step_N",
        "nu_assumed",
        "E_proxy_Pa",
        "area_E_proxy_Pa",
        "fit_steps",
        "late_steps",
        "hysteresis_gap_N",
        "hertz_late_mae_N",
        "array_late_mae_N",
        "hertz_interpolation_mae_N",
        "table_interpolation_mae_N",
        "E_Pa",
        "nu",
        "issues",
    ]
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        for r in report["results"]:
            s = r["summary"]
            cv = s["interpolation"] or {}
            writer.writerow(
                {
                    **r,
                    **s,
                    "issues": "、".join(s["issues"]),
                    "hertz_late_mae_N": s["models"]["tip_hertz"]["late_mae_N"],
                    "array_late_mae_N": s["models"].get("array", {}).get("late_mae_N"),
                    "hertz_interpolation_mae_N": cv.get("hertz_mae_N"),
                    "table_interpolation_mae_N": cv.get("lookup_mae_N"),
                }
            )
    with (out / "steps.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = [
            "name",
            "episode",
            "time_s",
            "frame",
            "split",
            "samples",
            "arm_mm",
            "tip_mm",
            "travel_mm",
            "Fz_N",
            "horizontal_N",
            "arm_linear_N",
            "tip_linear_N",
            "arm_hertz_N",
            "tip_hertz_N",
            "array_N",
            "taxels",
            "tactile_z_N",
        ]
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        for r in report["results"]:
            for step in r["steps"]:
                writer.writerow({"name": r["name"], "episode": r["episode"], **step})
    with (out / "loading.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "name", "tip_mm_from_1N", "monotone_force_N"])
        for r in report["results"]:
            s = r["summary"]
            cv = s["interpolation"]
            if cv:
                shift = cv["reference_mm"] - s["models"]["tip_hertz"]["x0_mm"]
                for x, y in cv["loading_table_mm_N"]:
                    writer.writerow([r["episode"], r["name"], x + shift, y])
    payload = json.dumps(
        {"report": report, "media": media},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    html = Path(__file__).with_name("press.html").read_text()
    (out / "index.html").write_text(html.replace("/*DATA*/", payload))
