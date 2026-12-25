"""Checks on synthetic geometry and colours, without capture files."""

import numpy as np
import pytest
import trimesh
from assembly import build, loft
from export import save_asset
from fill import below, liquid_level
from finish import validate
from material_layers import project_layers, transparent_profile
from mesh import mesh
from PIL import Image
from shape import Surface
from verify import load


def test_fill_integral():
    # 10 cm cube, usable volume 900 mL
    body = trimesh.creation.box(extents=[0.1] * 3)
    style = {"cap_from": 0.91, "tare_g": 20, "interior_fraction": 0.9}
    assert liquid_level(body, 20, style) is None
    for mass, level in [(245, -0.5), (470, 0), (695, 0.5)]:
        assert liquid_level(body, mass, style) == pytest.approx(level, abs=1e-6)
    for mass in [18, 920]:
        with pytest.raises(ValueError):
            liquid_level(body, mass, style)
    cut = below(body, 0)
    half = trimesh.creation.box(extents=[0.1, 0.1, 0.05])
    assert cut.is_volume
    np.testing.assert_allclose(cut.center_mass, [0, 0, -0.025], atol=1e-10)
    np.testing.assert_allclose(cut.moment_inertia, half.moment_inertia, atol=1e-12)


def test_local_layers():
    with pytest.raises(ValueError, match="训练视角"):
        validate({"layers": [{"view": "v0003"}]}, {"p1"})
    with pytest.raises(ValueError, match="亮度"):
        validate({"layers": [{"reject_dark": [100, 100]}]}, set())
    gray = np.full((3, 3), 110, "f")
    xyz = np.array([[0, -1, -0.6], [0, -1, 0.5], [0, -1, 0.97]])
    alpha = transparent_profile(xyz, {"cap_from": 0.85, "level": 0}, gray)
    assert 255 == alpha[2] > alpha[0] > alpha[1] > 0
    cfg = [{"rgba": [1, 2, 3, 255], "bounds": [[-1, -1, 0.9], [1, 1, 1]]}]
    before = alpha.copy()
    mask = project_layers(None, cfg, xyz, xyz, np.array([2, 2, 2]), gray, alpha)
    np.testing.assert_allclose(mask, before)
    np.testing.assert_array_equal(gray[2], [1, 2, 3])


def test_alpha_export(tmp_path):
    data = mesh(np.ones(Surface().size), np.zeros(3), w=32, h=24, stem=False)
    cfg = {
        "asset_name": "bottle",
        "measurements": {"width_mm": 50},
        "appearance": {"roughness": 0.19},
    }
    tex = np.full((32, 64, 4), 255, np.uint8)
    tex[:14, :, 3] = 65
    save_asset(tmp_path, data, tex, cfg)
    glb, rgba = load(tmp_path, "bottle")
    assert glb[0].visual.material.alphaMode == "BLEND"
    np.testing.assert_array_equal(rgba, tex)
    np.testing.assert_array_equal(
        np.asarray(Image.open(tmp_path / "opacity.png")), tex[:, :, 3]
    )
    assert "map_d opacity.png" in (tmp_path / "bottle.mtl").read_text()


def test_multi_part_and_loft():
    parts = [
        {"center": [0, 0, 0], "radii": [12, 10, 4], "round": 1},
        {"center": [0, 0, 0], "radii": [5, 5, 10], "cut": True},
    ]
    model = build({"span": [30, 26, 14], "samples": 80, "solids": parts})
    assert model.is_volume and model.euler_number == 0 and model.body_count == 1
    target = loft(
        {
            "rows": [[-1, 1, 1, 4, 0, 0, 8, 0.07, 0], [1, 1, 1, 4, 0.1, 0, 8, 0.07, 0]],
            "samples": 96,
        }
    )
    assert target.is_volume and target.euler_number == 2


def test_distributions():
    from fill import filled_inertia, split_inertia

    box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    for axis in "xyz":
        c, inertia, rho = split_inertia(box, 1, axis, 0, 1500)
        assert rho == pytest.approx(500)
        assert c["xyz".index(axis)] == pytest.approx(-0.0125)
        assert np.linalg.eigvalsh(inertia).min() > 0
    props = {"tare_g": 10, "level": 0}
    c, inertia, _ = filled_inertia(box, 510, props)
    assert c[2] == pytest.approx(-0.025 * 500 / 510)
    assert np.linalg.eigvalsh(inertia).min() > 0
    with pytest.raises(ValueError):
        filled_inertia(box, 600, props)


def test_obvious_axis_reversal_only():
    from guided import match_width_height

    obj = {"width_mm": 198, "height_mm": 62, "depth_mm": None}
    guide = {"aspect_xyz": [1, 1, 3.2], "check_width_height": True}
    assert match_width_height(obj, guide) == {**obj, "width_mm": 62, "height_mm": 198}
    assert obj["width_mm"] == 198
    assert match_width_height(obj, {}) == obj
    ambiguous = {"width_mm": 90, "height_mm": 88}
    assert match_width_height(ambiguous, guide) == ambiguous
    wrong = {"width_mm": 98, "height_mm": 62}
    assert match_width_height(wrong, guide) == wrong


def test_projected_labels_are_not_mirrored():
    from material_layers import panel_axes

    row = {"normal": [[0, 0, 1], 0.1, 0.5], "axes": [[0, 1, 0], [-1, 0, 0]]}
    np.testing.assert_equal(panel_axes(row), [[0, -1, 0], [-1, 0, 0]])
    np.testing.assert_equal(panel_axes(dict(row, flip_axis=1)), [[0, 1, 0], [1, 0, 0]])
    np.testing.assert_equal(panel_axes(dict(row, allow_reflection=True)), row["axes"])
    np.testing.assert_equal(
        panel_axes(dict(row, basis=np.diag([1, -1, 1]))), row["axes"]
    )


def test_coaxial_core():
    q = np.array([[0, 0.3, 0.5], [0.8, 0, 0.75], [0, 0, -0.46]])
    rgb = np.zeros((3, 3), "f")
    project_layers(
        None,
        [{"cylinder": [0, 0.4], "rgba": [80, 125, 50, 255]}],
        q,
        q,
        np.full(3, 2),
        rgb,
    )
    np.testing.assert_allclose(rgb, [[80, 125, 50], [0, 0, 0], [80, 125, 50]])


def test_translucent_renderer_retains_rear_wall():
    from evaluate import studio_camera
    from registration import Camera

    # Front red sheet, blue rear sheet viewed on the same ray.
    xyz = np.array([[0.0, 0, 1], [0, 5, 1], [5, 0, 1]])
    m = trimesh.Trimesh(
        np.vstack([xyz, xyz * 2]), [[0, 1, 2], [3, 5, 4]], process=False
    )
    uv = np.repeat([[0.25, 0.5], [0.75, 0.5]], 3, 0)
    camera = Camera("p1", np.eye(3), np.eye(3), np.zeros(3))
    tex = np.array([[[220, 0, 0, 100], [0, 0, 200, 180]]], np.uint8)
    data = (m, None, m.faces, uv, None)
    tinted = studio_camera(data, tex, camera, 5)
    tex[0, 1, :3] = 0
    clear = studio_camera(data, tex, camera, 5)
    assert int(tinted[0, 0, 2]) - int(clear[0, 0, 2]) > 60
    np.testing.assert_equal(tinted[4, 4], [244, 244, 240])
