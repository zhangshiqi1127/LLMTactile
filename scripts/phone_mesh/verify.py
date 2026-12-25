"""Validate a local run, including the scored GLB assets read from disk."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from evaluate import metrics, view
from export import geometry_check
from PIL import Image
from registration import scene


def load(folder, name):
    info = json.loads((folder / "info.json").read_text())
    glb = trimesh.load(folder / f"{name}.glb", process=False, force="mesh")
    if len(glb.faces) != info["geometry"]["triangles"]:
        raise ValueError(f"Wrong number of faces in {folder}")
    tex = np.asarray(glb.visual.material.baseColorTexture)
    assert list(tex.shape[1::-1]) == info["texture_px"]
    if "material" in info:
        m = glb.visual.material
        np.testing.assert_allclose(m.roughnessFactor, info["material"]["roughness"])
        if "metallic" in info["material"]:
            np.testing.assert_allclose(m.metallicFactor, info["material"]["metallic"])
        if "normal_source" in info["material"]:
            assert m.normalTexture is not None
            if folder.name == "asset":
                np.testing.assert_array_equal(
                    np.asarray(m.normalTexture),
                    np.asarray(Image.open(folder / "normal.png")),
                )
        if "alpha_cutoff" in info["material"]:
            assert m.alphaMode == "MASK" and tex.shape[-1] == 4
            np.testing.assert_allclose(m.alphaCutoff, info["material"]["alpha_cutoff"])
        if info["material"]["opacity"] < 1:
            assert m.alphaMode == "BLEND"
            np.testing.assert_allclose(
                m.baseColorFactor[3] / 255.0,
                info["material"]["opacity"],
                atol=1 / 255.0,
            )
    # Validate the actual float32 coordinates before fitting-space rescaling.
    # Scaling can mask a coplanarity problem on a thin bevel.
    native = trimesh.Trimesh(glb.vertices, glb.faces, process=False)
    native.merge_vertices(digits_vertex=10)
    assert (
        geometry_check(
            native, info.get("representation") == "hull", info.get("expected_handles")
        )
        == info["geometry"]
    )
    # Undo export orientation and convert from physical units back to the
    # unit-radius SfM coordinates used by the fixed validation cameras.
    v = glb.vertices[:, [0, 2, 1]] * [1, -1, 1]
    np.testing.assert_allclose(np.ptp(v, axis=0) * 1000, info["xyz_mm"], atol=0.0001)
    glb.vertices = v / info["metres_per_fit_unit"] + info["center_in_fit_coordinates"]
    uv = glb.visual.uv.copy()
    uv[:, 1] = 1 - uv[:, 1]
    check = trimesh.Trimesh(glb.vertices, glb.faces, process=False)
    check.merge_vertices(digits_vertex=6)
    assert (
        geometry_check(
            check, info.get("representation") == "hull", info.get("expected_handles")
        )
        == info["geometry"]
    )
    return (glb, None, glb.faces, uv, None), tex


def verify(root):
    work = root / "work"
    cfg = json.loads((root / "config.json").read_text())
    c, _, _ = scene(work)
    test = set(cfg["holdout"])
    base = cfg["asset_name"]
    train = set(json.loads((work / "calibration.json").read_text())["training_names"])
    if cfg.get("method") == "orbit":
        cal = json.loads((work / "calibration.json").read_text())
        actual = set(c) - test
        if cfg.get("camera_method") == "sfm":
            calibrators = {
                key for ends in cal["interpolation"].values() for key in ends
            }
            mapped = {p.stem for p in (work / "sfm").glob("*/*.png")}
            assert not mapped & test
            if cfg.get("geometry") == "hull":
                assert (
                    mapped == set(cal["sfm_inputs"]) and (train | calibrators) <= mapped
                )
                assert all(int(k[1:]) % 2 == 0 for k in mapped if k.startswith("v"))
            else:
                assert mapped == train | calibrators
            assert len(np.load(work / "cloud.npy")) >= 200
        if cfg.get("geometry") in ("guided", "outline"):
            from reconstruction import interpolate

            assert all(set(pair) <= train for pair in cal["interpolation"].values())
            for name, (a, b) in cal["interpolation"].items():
                assert int(name[1:]) == int(a[1:]) + 1
                expected = interpolate(c[a], c[b], 0.5, name)
                for key in ("K", "R", "C"):
                    np.testing.assert_allclose(
                        getattr(c[name], key), getattr(expected, key)
                    )
            assert set(cfg["texture_weights"]) == set(cfg["texture_views"])
            if cfg["geometry"] == "outline":
                guide = json.loads((root / "reconstruction.json").read_text())
                assert (
                    guide["auto_generated"]
                    and guide["template"]["family"] == cfg["outline_family"]
                )
                assert (
                    set(json.loads((work / "training_iou.json").read_text())) == train
                )
                assert guide["media_sha256"] == list(
                    json.loads((work / "hashes.json").read_text()).values()
                )
            if "appearance" in cfg:
                from finish import validate

                style = cfg["appearance"]
                validate(style, set(cfg["texture_views"]) - test)
                assert {p["view"] for p in style.get("faces", {}).values()} <= set(
                    cfg["texture_views"]
                )
                for field in ("sheet", "shell"):
                    if field in style:
                        assert set(style[field]) <= set(cfg["texture_views"])
                sources = {p["view"] for p in style.get("wrap", [])}
                frames = set(cfg["panel_frames"])
                assert not sources & test
                assert sources <= (
                    set(cfg["texture_views"]) | set(style.get("extra", []))
                )
                assert frames == {k for k in sources if k.startswith("v")}
                assert all(
                    int(k[1:]) % 2 == 0 and (work / "material" / f"{k}.png").is_file()
                    for k in frames
                )
        assert set(cal["interpolation"]) == test
        assert all(int(k[1:]) % cal["step"] for k in test)
        assert all(int(k[1:]) % cal["step"] == 0 for k in train if k.startswith("v"))
        assert test.isdisjoint(cfg["release_extra_photos"])
        for a, b in cal["interpolation"].values():
            assert (
                int(b[1:]) - int(a[1:]) == cal["step"] and not int(a[1:]) % cal["step"]
            )
        assert all(
            (work / d / (k + ".png")).is_file()
            for d in ["masks", "rgb"]
            for k in train | test
        )
    else:
        actual = {p.stem for p in (work / "sfm").glob("*/*.png")}
    assert train == actual and not (train & test)
    assert set(cfg["texture_views"]) <= train and set(c) == train | test
    assert (set(cfg.get("top_tip", {})) | set(cfg.get("bottom_center", {}))) <= train
    results = json.loads((root / "benchmark/metrics.json").read_text())
    variants = {k: load(root / "benchmark" / k, base) for k in ("direct", "optimized")}
    final, tex = load(root / "asset", base)
    np.testing.assert_allclose(
        final[0].vertices, variants["optimized"][0][0].vertices, atol=1e-6
    )
    np.testing.assert_array_equal(tex, np.asarray(Image.open(root / "asset/skin.png")))
    for suffix in [".obj", "_surface.ply"]:
        m = trimesh.load(root / "asset" / (base + suffix), process=False, force="mesh")
        if suffix == ".obj":
            assert np.isfinite(m.visual.uv).all()
            np.testing.assert_array_equal(tex, np.asarray(m.visual.material.image))
            m.merge_vertices(merge_tex=True, merge_norm=True)
        info = json.loads((root / "asset/info.json").read_text())
        assert (
            geometry_check(
                m, info.get("representation") == "hull", info.get("expected_handles")
            )
            == info["geometry"]
        )
        if "measurements" in cfg:
            np.testing.assert_allclose(m.extents * 1000, info["xyz_mm"], atol=0.0001)
            if cfg.get("axis_dimensions"):
                for dimension in ("width_mm", "height_mm", "depth_mm"):
                    value = cfg["measurements"].get(dimension)
                    if value is not None:
                        assert abs(info["dimensions"][dimension] - value) < 1e-4
            if info["scale_from"] != "unscaled":
                axis = info["scale_from"] + "_mm"
                assert abs(info["dimensions"][axis] - cfg["measurements"][axis]) < 1e-4
        else:
            assert abs(m.extents[2] * 1000 - cfg["height_mm"]) < 1e-4
    if cfg.get("alternative_width_mm"):
        other, _ = load(root / "by_width", base)
        np.testing.assert_allclose(final[0].vertices, other[0].vertices, atol=1e-6)
    for k in sorted(test):
        observed = np.asarray(Image.open(work / "masks" / f"{k}.png")) > 127
        im = np.asarray(Image.open(work / "rgb" / f"{k}.png"))
        renders = {
            key: view(data, tex, c[k], observed.shape)
            for key, (data, tex) in variants.items()
        }
        common = np.logical_and.reduce(
            [observed] + [mask for _, mask in renders.values()]
        )
        for key, (rgb, mask) in renders.items():
            scores = metrics(im, observed, rgb, mask, common)
            for measure, tol in [
                ("iou", 0.0001),
                ("texture_ncc", 0.0005),
                ("boundary_pct", 0.01),
            ]:
                if scores[measure] is None or results[key][k][measure] is None:
                    assert scores[measure] is results[key][k][measure]
                    continue
                if abs(scores[measure] - results[key][k][measure]) > tol:
                    raise ValueError(f"GLB reprojection changed {key}/{k}/{measure}")
    print(
        f"Passed: {len(train)} training and {len(test)} validation views, geometry, UV texture and saved GLB reprojections."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
