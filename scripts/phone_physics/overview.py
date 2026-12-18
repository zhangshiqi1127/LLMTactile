"""Build the batch dashboard exclusively from already computed, versioned results."""

import csv
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

from .records import ROOT, read, write


def summarize(out, job):
    if not job["directory"]:
        return {**job, "native_status": "failed", "log": quote(job["name"] + ".log")}
    folder = out.parent / job["directory"]
    r = read(folder / "physics.json")
    v = r["estimated"]
    s = r["sources"]
    d = r["diagnostics"]
    c = d["compliance"] or {}
    g = r["geometry"]
    mesh = (ROOT / g["file"]).parents[1]
    check = folder / "native_check.json"

    native = read(check) if check.is_file() else {}

    def link(path):
        return quote(os.path.relpath(path, out)) if path.is_file() else None

    def count(kind):
        return sum(t[kind] for t in d["counts"].values())

    def total(key):
        return sum(t[key] for t in r["episodes"])

    a, b = c.get("check_gap_mae_mm", [None, None])
    return {
        "name": r["name"],
        "split": r["split"],
        "model": v["model"],
        "mass_g": round(v["mass_kg"] * 1000, 6) if v["mass_kg"] else None,
        "density_kg_m3": v["density_kg_m3"],
        "friction": v["friction"],
        "friction_source": s["friction"],
        "nu": v.get("nu"),
        "nu_source": s.get("nu"),
        "E_Pa": v.get("E_Pa"),
        "E_source": s.get("E_Pa"),
        "prior_E_Pa": r["prior"].get("E_Pa"),
        "candidate_E_Pa": c.get("candidate_Pa"),
        "accepted": c.get("accepted"),
        "decision": c.get("reason", g.get("compression_warning")),
        "fit_bouts": c.get("train_bouts"),
        "check_ramps": c.get("check_count"),
        "cv_prior_mm": c.get("leave_one_bout_prior_mm"),
        "cv_fit_mm": c.get("leave_one_bout_gap_mae_mm"),
        "check_prior_mm": a,
        "check_candidate_mm": b,
        "check_exported_mm": b if c.get("accepted") else a,
        "frames": total("frames"),
        "contact_frames": total("contact_frames"),
        "action_frames": total("action_frames"),
        "weak_contact_frames": total("weak_contact_frames"),
        "original_frames": total("original_frames"),
        "grasp": count("grasp"),
        "press": count("press"),
        "slide": count("slide"),
        "slip": count("slip"),
        "lifts": d["lifts"],
        "press_slopes": sum(map(len, d["press_N_mm"].values())),
        "slide_ratios": sum(map(len, d["slide_diagnostic"].values())),
        "gravity_error": native.get(
            "fem_relative_error", native.get("rigid_relative_error")
        ),
        "vertex_rms": native.get("fem_vertex_relative_rms"),
        "dt_s": native.get("dt_s"),
        "native_status": "failed"
        if job["returncode"]
        else "ok"
        if check.exists()
        else "skipped",
        "directory": folder.name,
        "report": link(folder / "index.html"),
        "genesis": link(folder / "genesis.json"),
        "mesh": link(mesh / "viewer.html"),
        "native_check": link(check),
        "log": link(out / (job["name"] + ".log")),
        "warnings": r["warnings"],
    }


def package(out, rows):
    """A compact checked subset for simulation, excluding all video and raw observations."""
    from zipfile import ZIP_DEFLATED, ZipFile

    eligible = [
        r
        for r in rows
        if r.get("native_status") == "ok"
        and r.get("genesis")
        and r.get("gravity_error") is not None
    ]
    if not eligible:
        return False
    with ZipFile(out / "simulation.zip", "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "README.txt",
            "本包仅含本批通过质量和自由落体检查的物体。\nmesh.obj 为本次检查用的米制网格，Z 轴向上。刚体使用凸化并按 mass_kg 重新设置质量。\n软体的 fem_material、fem_options 分别传给 Genesis 的 FEM.Elastic 和 FEMOptions，若有 sim_options 与 fem_mesh_options 请一并使用。体积网格生成参考 scripts/phone_physics/native.py。\n每件的 evidence.json 标注参数来源和假设。先验未经标定，夹压估计为等效响应，不保证真实接触精度。\n",
        )
        for row in eligible:
            folder = out.parent / row["directory"]
            p = read(folder / "physics.json")
            base = row["name"] + "/"
            for filename in ("genesis.json", "native_check.json", "smoke.obj"):
                archive.write(
                    folder / filename,
                    base + ("mesh.obj" if filename == "smoke.obj" else filename),
                )
            info = {
                k: p[k]
                for k in (
                    "name",
                    "estimated",
                    "prior",
                    "sources",
                    "warnings",
                    "geometry",
                    "diagnostics",
                    "split",
                )
            }
            archive.writestr(
                base + "evidence.json",
                json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
            )
    return True


def build(out):
    rows = [summarize(out, r) for r in read(out / "runs.json")]
    write(out / "summary.json", rows)
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        for r in rows:
            row = r | {"warnings": " ".join(r.get("warnings", []))}
            writer.writerow(
                {
                    k: (
                        "'" + x
                        if isinstance(x, str) and x.startswith(("=", "+", "-", "@"))
                        else x
                    )
                    for k, x in row.items()
                }
            )
    data = json.dumps(rows, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = Path(__file__).with_name("dashboard.html").read_text()
    from .replay_report import report

    if report(out, read(out / "runs.json")):
        page = page.replace(
            "<!--bundle-->", '<a href="replay.html">双指回放</a><!--bundle-->'
        )
    if (out / "arm/index.html").is_file():
        page = page.replace(
            "<!--bundle-->", '<a href="arm/index.html">整手诊断</a><!--bundle-->'
        )
    if package(out, rows):
        page = page.replace("<!--bundle-->", '<a href="simulation.zip">仿真包</a>')
    (out / "index.html").write_text(page.replace("__DATA__", data))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
