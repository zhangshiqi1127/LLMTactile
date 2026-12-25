"""从已通过回读校验的结果生成外观完全相同、称重不同的版本。"""

import argparse
import json
import math
import re
import shutil
from pathlib import Path

from auto import package, quality, reserve
from report import viewer
from verify import verify


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def mass_variant(source, name, mass_g):
    cfg = json.loads((source / "config.json").read_text())
    base = cfg["asset_name"]
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", name)
        or name == base
        or not math.isfinite(mass_g)
        or mass_g <= 0
    ):
        raise ValueError("请使用不同的物体名和有效的正质量")
    if "transparent_profile" in cfg.get("appearance", {}):
        raise ValueError("含液面材质的容器改变称重后需要重新计算液位和贴图")
    if not (source / (base + ".zip")).exists():
        raise ValueError("请选用完成校验与打包的版本目录")
    dst = reserve(name, None)
    shutil.copytree(
        source, dst, ignore=shutil.ignore_patterns("*.zip"), dirs_exist_ok=True
    )
    obj = cfg["measurements"]
    obj.update(name=name, mass_g=mass_g)
    cfg.update(asset_name=name, visual_source=source.name)
    save(dst / "config.json", cfg)
    save(dst / "object.json", obj)
    for folder in ("asset", "benchmark/direct", "benchmark/optimized"):
        loc = dst / folder
        info = json.loads((loc / "info.json").read_text())
        info.update(mass_g=mass_g, visual_source=source.name)
        save(loc / "info.json", info)
        for suffix in (".glb", ".obj", ".mtl", "_surface.ply"):
            old = loc / (base + suffix)
            if old.is_file():
                new = old.rename(loc / (name + suffix))
                if suffix == ".obj":
                    new.write_text(
                        new.read_text()
                        .replace(f"mtllib {base}.mtl\n", f"mtllib {name}.mtl\n")
                        .replace(f"o {base}\n", f"o {name}\n")
                    )
    results = json.loads((dst / "benchmark/metrics.json").read_text())
    quality(dst, cfg, results)
    viewer(dst, cfg, results)
    verify(dst)
    package(dst, name)
    return dst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("name")
    parser.add_argument("mass_g", type=float)
    print(mass_variant(**vars(parser.parse_args())))
