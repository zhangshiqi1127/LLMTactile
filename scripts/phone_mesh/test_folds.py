"""Synthetic checks on untextured walls, relief and cutout rendering."""

import numpy as np
import pytest
import trimesh
from assembly import build
from export import geometry_check, save_asset
from folds import compressed_seams, pleated_shell, rolled_strip
from mesh import mesh, raster
from sculpt import refine
from shape import Surface
from verify import load
from visibility import weave


def test_pleats_return_with_open_channel():
    # At x=0 a plane sees the core and a separate annulus.
    m = pleated_shell(
        {
            "folds": 5,
            "samples": 80,
            "path": [[-4, 1], [3, 1], [3, 2], [-3, 2], [-3, 2.35], [4, 2.35]],
            "warp": [[-4, 0.08, 5, 0.05, 0], [4, 0.11, 0, 0, 0]],
        }
    )
    geometry_check(m, expected_handles=0)
    section = m.section([1, 0, 0], [0.05, 0, 0])
    assert len(section.discrete) == 3
    assert m.volume < 0.7 * m.convex_hull.volume


def test_open_ribbon():
    m = build(
        {
            "span": [30, 32, 32],
            "samples": 88,
            "solids": [
                {
                    "center": [0, 0, 0],
                    "radii": [7, 9, 10],
                    "sleeve": {"wall": 2, "ripple": 0.05, "waves": 3},
                }
            ],
            "exterior_only": True,
            "triangles": 7000,
            "envelope": [0.8, 0.5],
        }
    )
    geometry_check(m, expected_handles=1)
    assert len(m.section([0, 1, 0], m.bounds.mean(axis=0)).discrete) == 2


def test_roll_and_sealed_fins():
    roll = rolled_strip({"turns": 4.5, "fraction": 0.62})
    geometry_check(roll, expected_handles=0)
    assert 0.43 < roll.volume / roll.convex_hull.volume < 0.79
    end = [10, 4, 0.15, 0, 0, 1]
    m = compressed_seams(
        {
            "samples": 96,
            "sections": [[-10, *end[1:]], [0, 4, 2, 0, 0, 0], end],
            "bend": 0.1,
        }
    )
    geometry_check(m, expected_handles=0)
    assert np.ptp(m.vertices[m.vertices[:, 0] > 9, 2]) < 0.25 * m.extents[2]
    with pytest.raises(ValueError):
        rolled_strip({"turns": 3, "fraction": 1})


def test_cutout_keeps_depth_of_second_layer():
    xy = np.array([[0.0, 0.0], [0.0, 5.0], [5.0, 0.0]])
    projected = np.c_[np.vstack([xy, xy]), np.repeat([1.0, 2.0], 3)]
    idx = np.arange(6).reshape(2, 3)
    uv = np.repeat([[0.25, 0.5], [0.75, 0.5]], 3, axis=0)
    depth, image = raster(
        projected, idx, idx, uv, 4, 4, True, False, np.array([[False, True]])
    )
    assert depth[0, 0] == 2
    assert image[0, 0, 0] == pytest.approx(0.75)


def test_mask_survives_glb(tmp_path):
    data = mesh(np.ones(Surface().size), np.zeros(3), w=32, h=24, stem=False)
    style = {"pitch": 0.04, "thread_fraction": 0.4}
    tex = np.full((32, 64, 4), 255, np.uint8)
    q = np.c_[np.linspace(0, 1, 2048), np.zeros((2048, 2))]
    tex[:, :, 3] = (weave(q, np.tile([0, 0, 1], (len(q), 1)), style) * 255).reshape(
        32, 64
    )
    save_asset(
        tmp_path,
        data,
        tex,
        {
            "asset_name": "cloth",
            "measurements": {"width_mm": 60},
            "appearance": {"weave": style},
        },
    )
    model, rgba = load(tmp_path, "cloth")
    assert model[0].visual.material.alphaMode == "MASK"
    np.testing.assert_array_equal(tex, rgba)
    assert rgba[:, :, 3].min() == 0 and rgba[:, :, 3].max() == 255


def test_stamp_changes_shape_without_changing_extents():
    box = trimesh.creation.box(extents=[2, 1, 0.5])
    raised = refine(
        box,
        {"sculpt": {"subdivide": 3, "stamps": [[0, 0, 0.35, 0.7, 4, -0.23]]}},
        None,
        [],
    )
    np.testing.assert_allclose(raised.extents, box.extents)
    assert raised.volume < 0.999 * box.volume
    assert (
        raised.vertices[np.linalg.norm(raised.vertices[:, :2], axis=1) < 0.03, 2].max()
        < 0.21
    )


def test_fitted_cord_and_tag():
    spec = {
        "span": [26, 24, 17],
        "samples": 84,
        "solids": [{"center": [0, 0, 0], "radii": [7, 4, 4]}],
        "cords": [
            {
                "path": [[-3, 0, 0], [-4, -6, 0], [0, -9, 0], [4, -6, 0], [3, 0, 0]],
                "radius": 1.1,
            }
        ],
    }
    m = build(spec)
    geometry_check(m, expected_handles=1)
    weight = m.vertex_attributes["cord"]
    assert weight.shape == (len(m.vertices),)
    assert weight.min() == 0 and weight.max() == 1
    spec["cords"][0]["radius"] = 0.01
    with pytest.raises(ValueError, match="体素"):
        build(spec)


def test_cord_guide_rejects_invalid_material_and_path():
    from guided import validate

    spec = {
        "span": [20, 20, 20],
        "samples": 80,
        "solids": [{"center": [0, 0, 0], "radii": [2, 2, 2]}],
        "cords": [{"path": [[0, 0, 0], [1e6, 0, 0]], "radius": 1}],
    }
    with pytest.raises(ValueError, match="cord_rgb"):
        validate({"template": spec}, 0)
    with pytest.raises(ValueError, match="超出建模范围"):
        build(spec)


def test_crimp_thin_end_closes_in_metres():
    end = [4, 0.15, 0.3, 0, 1]
    spec = {
        "samples": 188,
        "sections": [[-10, *end], [0, 4, 2, 0, 0, 0], [10, *end]],
        "bend": 0.25,
        "crimp": [0.7, 0.065],
        "seal_bend": 0.5,
        "corner_extension": 0.4,
    }
    m = compressed_seams(spec)
    m.vertices = (m.vertices * 0.001).astype("f")
    geometry_check(m, expected_handles=0)
    assert m.area_faces.min() > 1e-15
    with pytest.raises(ValueError):
        compressed_seams(dict(spec, samples=187))


def test_winding_preserves_central_shaft():
    spec = {
        "folds": 6,
        "samples": 96,
        "path": [[-6, 1], [4, 1], [4, 2], [-5, 2], [-5, 2.4], [5, 2.4]],
        "core": 1,
        "warp": [[-6, 0.06, 0, 0, 0], [5, 0.06, 0, 0, 0]],
    }
    old = pleated_shell(spec)
    new = pleated_shell(dict(spec, winding=[-5, 3, 0.48]))
    geometry_check(new, expected_handles=0)
    np.testing.assert_allclose(old.vertices[:96], new.vertices[:96], atol=1e-8)
    assert not np.allclose(old.vertices, new.vertices)
