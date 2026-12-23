"""Re-evaluate the existing indentation templates with the exported elastic energy."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
TARGET = HERE / "corotated.json"


def compute(row):
    import trimesh

    from scripts.phone_physics.assets import digest
    from scripts.phone_physics.press_fem import template
    from scripts.phone_physics.press_shape import prepare

    m = row["model"]
    path = ROOT / row["mesh"]["file"]
    if digest(path) != row["mesh"]["sha256"]:
        raise ValueError(row["name"])
    mesh = prepare(trimesh.load(path, process=False), row.get("setup", {}))
    out = template(
        mesh,
        m["nu"],
        m["radius_mm"],
        m["offset_mm"],
        m["penalty_per_mm"],
        [x[0] for x in m["curve"]],
        corotated=True,
        valid_prefix=True,
    )
    out.update(mesh_sha256=row["mesh"]["sha256"], setup=row.get("setup", {}))
    print(row["name"], len(out["curve"]), out["curve"][-1][:2], out["stop"], flush=True)
    return "ph_" + row["name"].lower(), out


def main(workers):
    records = json.loads((HERE / "observations.json").read_text())
    sources = records["sha256"]
    expected = {
        s
        for s, v in records["press"].items()
        if "unit_curve_mm_N_per_MPa" in v.get("fit", {})
    }
    rows = []
    import hashlib

    for folder, sha in sources.items():
        if not folder.startswith("press_"):
            continue
        content = (
            ROOT / "outputs/phone_physics" / folder / "estimates.json"
        ).read_bytes()
        if hashlib.sha256(content).hexdigest() != sha:
            raise ValueError(folder)
        rows.extend(
            x
            for x in json.loads(content)["results"]
            if "ph_" + x["name"].lower() in expected
        )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(compute, rows))
    if set(results) != expected:
        raise ValueError("缺少指定软体压入模板")
    TARGET.write_text(
        json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default=1, type=int)
    main(ap.parse_args().workers)
