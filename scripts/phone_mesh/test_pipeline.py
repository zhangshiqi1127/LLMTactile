"""Fast input and geometry checks, independent of private phone captures."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
from auto import initialize, inventory, metadata, reserve
from ellipsoid import candidates, principal
from evaluate import metrics
from export import save_asset
from mesh import mesh
from orbit import color_model, lift, mask_for, rotation
from routing import identify
from scipy.spatial.transform import Rotation
from shape import Surface
from sweep import initial, seed


class Pipeline(unittest.TestCase):
    def test_appearance_sources_and_material_limits(self):
        from finish import validate
        from panel_alignment import refine

        for group in ["swatches", "patches", "discs"]:
            with self.assertRaisesRegex(ValueError, "训练视角"):
                validate({group: [{"view": "v0011"}]}, {"p1"})
        with self.assertRaises(ValueError):
            validate({"metallic": 2}, set())
        with self.assertRaises(ValueError):
            validate(
                {"patches": [{"view": "p1", "axis": "z", "bounds": [1, 1]}]}, {"p1"}
            )
        with self.assertRaisesRegex(ValueError, "训练帧"):
            refine(
                None,
                {"v0011": 1, "v0010": 2},
                {"appearance": {"wrap": [{"rails": []}]}, "holdout": ["v0011"]},
                None,
                {"v0011": ["v0010", "v0011"]},
            )

    def test_rail_height_and_overlap(self):
        from wrap_texture import rail_xy

        item = {
            "rails": [
                [0, [[0, 1], [10, 1]]],
                [0.25, [[0, 4], [10, 8]]],
                [1, [[0, 11], [10, 11]]],
            ]
        }
        u = np.array([0.0, 0.5, 1.0, 1.0])
        result = rail_xy(item, u, np.array([0.0, 0.25, 0.625, 1.0]))
        np.testing.assert_allclose(result, [[0, 1], [5, 6], [10, 9.5], [10, 11]])
        item["rails"][1][0] = 1.0
        with self.assertRaises(ValueError):
            rail_xy(item, u, u)

    def test_material_grain_seam_and_flat_normals(self):
        from finish import grain, relief_map

        image = np.random.default_rng(44).uniform(0, 255, (24, 21, 3)).astype("f")
        samples = grain(
            image,
            np.array([[0.2, 0.44, 0.26]] * 2, "f"),
            np.array([[0.1, 0.3, 0.95]] * 2, "f"),
            670,
        )
        self.assertTrue(np.isfinite(samples).all())
        self.assertEqual(samples[0], samples[1])
        normals = relief_map(np.full((48, 96, 3), 170, "uint8"), 0.3, [])
        np.testing.assert_array_equal(
            normals, np.broadcast_to([128, 128, 255], (24, 48, 3))
        )

    def test_only_consistent_pairs_update(self):
        from panel_alignment import reliable

        a = {"ncc": [0.10, 0.19], "iou": [0.96, 0.955], "yaw_deg": 3}
        self.assertTrue(reliable(a, a))
        for change in [{"ncc": [0.1, 0.11]}, {"iou": [0.96, 0.9]}, {"yaw_deg": -10}]:
            self.assertFalse(reliable(a, a | change))

    def test_carton_faces(self):
        from wrap_texture import apply_faces, panel_map, stage

        # Image top-left is the near corner only on certain faces.
        corners = [[15, 15], [285, 15], [285, 285], [15, 285]]
        cfg = {"holdout": ["v0011"], "texture_views": ["p1"]}
        style = {"faces": {"+z": {"view": "p1", "corners": corners}}}
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "rgb").mkdir()
            im = np.zeros((30, 30, 3), np.uint8)
            im[:15, :15, 2] = 255
            im[15:, 15:, 1] = 255
            cv2.imwrite(str(work / "rgb/p1.png"), im)
            stage(work, work, cfg, style)
            p = np.array([[-0.4, -0.4, 0.5], [0.4, 0.4, 0.5], [0.0, 0.0, -0.5]])
            out = np.full((3, 3), 32.0)
            n = np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1]])
            apply_faces(work, style, [SimpleNamespace(extents=np.ones(3))], p, n, out)
            np.testing.assert_array_equal(out, [[255, 0, 0], [0, 255, 0], [32, 32, 32]])
            style["faces"]["+z"]["view"] = "v0011"
            with self.assertRaises(ValueError):
                stage(work, work, cfg, style)
        with self.assertRaises(ValueError):
            panel_map(corners[::-1])

    def test_rims_and_pleats(self):
        from guided import outline_seed, prior
        from hull import uv_chart
        from layer_color import layers, zones
        from mesh import chart_grid, load_fit

        xy = outline_seed({"rims": [[100, 50, 60, 20, 0], [100, 180, 40, 12, 0]]})
        np.testing.assert_allclose(np.ptp(np.reshape(xy, (-1, 2)), axis=0), [120, 162])
        with self.assertRaises(ValueError):
            outline_seed({"rims": [[0, 0, 1, 0, 0]]})
        for spec in [
            {
                "family": "pleated",
                "rings": [[0, 0.6], [0.7, 0.9, 9, 0.08, 0.05, 10], [1, 0.45]],
            },
            {"family": "sheet", "thickness": 0.1, "bend": 0.25},
        ]:
            m, _ = prior({"template": spec, "aspect_xyz": [2, 2, 1]}, {})
            data = load_fit(
                uv_chart(m, "direct"), "direct", None, {"geometry": "guided"}
            )
            p, _, valid = chart_grid(data, 128, 256)
            if spec["family"] == "sheet":
                self.assertEqual(set(layers(data, valid, {"sheet": []})), {0, 1})
                continue
            cfg = {
                "ring_count": 3,
                "appearance": {"zones": [{"rings": [0, 1], "brightness": [90, 255]}]},
            }
            ids, (lo, _) = zones(data, valid, p[valid], cfg)
            self.assertEqual(set(ids), {0, 1})
            np.testing.assert_array_equal(ids == 1, lo == 90)
            cfg["appearance"]["zones"] = [{"parts": [3]}]
            with self.assertRaises(ValueError):
                zones(data, valid, p[valid], cfg)

    def test_translucent_export(self):
        from verify import load
        from wrap_texture import stage

        data = mesh(np.ones(Surface().size), np.zeros(3), w=32, h=24, stem=False)
        cfg = {
            "asset_name": "test",
            "measurements": {"width_mm": 50},
            "holdout": [],
            "texture_views": [],
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                stage(root, root, cfg, {"opacity": 0})
            stage(root, root, cfg, {"opacity": 0.23, "roughness": 0.17})
            save_asset(root, data, np.full((32, 64, 3), 122, np.uint8), cfg)
            load(root, "test")
            self.assertIn("d 0.23\n", (root / "test.mtl").read_text())

    def test_hollow_profile_and_handle(self):
        from export import geometry_check
        from guided import prior, segment

        guide = {
            "aspect_xyz": [3, 2, 3],
            "expected_handles": 1,
            "template": {
                "family": "profile",
                "profiles": [
                    {"points": [[0, 0], [1, 0], [1, 3], [0.8, 3], [0.8, 0.2], [0, 0.2]]}
                ],
                "extrusions": [
                    {
                        "half_width": 0.18,
                        "round": 0.055,
                        "points": [
                            [0.93, 0.5],
                            [1.85, 0.5],
                            [1.85, 2.55],
                            [0.93, 2.55],
                            [0.93, 2.3],
                            [1.6, 2.3],
                            [1.6, 0.75],
                            [0.93, 0.75],
                        ],
                    }
                ],
            },
        }
        body, size = prior(guide, {"height_mm": 99, "width_mm": 105})
        np.testing.assert_allclose(size, np.array([105, 70, 99]) / 52.5)
        self.assertTrue(body.is_volume)
        self.assertEqual(body.euler_number, 0)
        with self.assertRaises(ValueError):
            geometry_check(body)
        with self.assertRaises(ValueError):
            prior(dict(guide, aspect_xyz=[3, 0, 3]), {})
        img = np.zeros((300, 300, 3), "uint8")
        img[20:270, 20:270] = 230
        img[90:210, 90:210] = 0
        mask = segment(
            img,
            [20, 20, 270, 20, 270, 270, 20, 270],
            4,
            [[90, 90, 210, 90, 210, 210, 90, 210]],
        )
        self.assertEqual(mask[150, 150], 0)
        self.assertEqual(mask[50, 50], 255)

    def test_unprinted_inner_wall(self):
        from surface_color import plain_lining

        p = np.array(
            [[0.8, 0, 0], [0.8, 0, 0.5], [0.8, 0, -0.5], [0.96, 0, 0], [0, 0, -1]]
        )
        n = np.array([[-1, 0, 0]] * 3 + [[1, 0, 0], [0, 0, -1]])
        rgb = np.repeat(np.array([[170.0], [180.0], [45.0], [17.0], [21.0]]), 3, axis=1)
        plain_lining(rgb, p, n, [2, 2, 2], [0, 0], np.ones(5))
        self.assertGreater(rgb[2, 0], 150)
        np.testing.assert_equal(rgb[3:, 0], [17, 21])

    def test_outline_surfaces(self):
        from guided import frame, prior
        from mesh import project_mesh

        dims = {"width_mm": 70, "height_mm": 42, "depth_mm": 68}
        for spec in [
            {"family": "sheet", "bend": -0.45, "thickness": 0.12},
            {"family": "sheet", "bend": 0.6, "thickness": 0.08},
            {
                "family": "vessel",
                "flutes": 20,
                "opening": 0.83,
                "base": 0.59,
                "wall": 0.013,
            },
        ]:
            body, size = prior({"template": spec}, dims)
            self.assertTrue(body.is_volume)
            self.assertEqual(body.euler_number, 2)
            np.testing.assert_allclose(body.extents, size)
            if spec["family"] == "vessel":
                cam = frame(
                    "test", np.r_[0, 90, 0, 0.5, 0.5, np.log(0.34), np.log(1.6)], 200
                )
                data = body, None, body.faces, np.zeros((len(body.vertices), 2)), None
                depth = project_mesh(data, cam, 200, 200)[0]
                # A vertical ray through the opening must touch the floor, not a lid.
                self.assertGreater(depth[100, 100] - np.min(depth), 0.9 * size[2])
                self.assertLess(depth[100, 100], 1e4)
        for spec in [
            {"family": "sheet", "bend": 0.5, "thickness": 0},
            {"family": "unknown"},
        ]:
            with self.assertRaises(ValueError):
                prior({"template": spec}, dims)

    def test_outline_contrast_and_rejection(self):
        from adaptive import propose, vessel_guide
        from proposals import candidates

        img = np.full((240, 360, 3), 171, np.uint8)
        self.assertEqual(candidates(img), [])
        cv2.circle(img, (178, 119), 63, (40, 80, 200), -1)
        region = candidates(img)[0]
        self.assertGreater(region.circularity, 0.92)
        self.assertLess(abs(region.span - 126), 9)
        with self.assertRaises(ValueError):
            vessel_guide(
                {"p1": (img, region), "p2": (img, region)},
                {"width_mm": 55, "height_mm": 30},
            )
        for dims in [{}, {"width_mm": 1, "height_mm": 5}]:
            with self.assertRaises(ValueError):
                propose(None, {"measurements": dims})

    def test_sheet_sides_and_markings(self):
        from layer_color import complete, condition

        pts = np.ones((40, 3), "f")
        labels = np.repeat([0, 1], 20)
        centers = {"sheet": np.array([225, 211, 159], "f")}
        style = {"sheet": ["p1", "v0004"]}
        local = np.tile(centers["sheet"], (len(pts), 1))
        for camera, layer in [("p1", 1), ("v0004", 0)]:
            rgb = local.copy()
            rgb[2::20] *= 0.24
            weight = np.ones(len(pts), "f")
            condition(camera, rgb, weight, labels, style, centers, local)
            self.assertTrue((weight[labels == layer] > 0.95).all())
            self.assertTrue((weight[labels != layer] == 0).all())
        colors = local.copy()
        colors[:20] = [11, 45, 77]
        mass = np.ones(40, "f")
        mass[[2, 22]] = 0
        filled = complete(pts, colors, colors, mass, labels, style, centers)
        np.testing.assert_allclose(filled[[2, 22]], colors[[2, 22]], atol=0.1)

    def test_outline_feature_gate(self):
        from outline_features import matches

        rng = np.random.default_rng(71)
        p = rng.uniform(20, 330, (40, 2))
        desc = rng.random((40, 128)).astype("f")
        self.assertIsNotNone(matches((p, desc), (p @ [[0, 1], [-1, 0]] + 15, desc)))
        self.assertIsNone(matches((p, desc), (p * [1, -1] + 12, desc)))
        self.assertIsNone(matches((p, desc), (p[:2], desc[:2])))

    def test_material_views_use_only_training(self):
        from wrap_texture import stage

        with TemporaryDirectory() as d:
            cfg = {"holdout": ["v0021"], "texture_views": ["p1", "v0020"]}
            with self.assertRaises(ValueError):
                stage(Path(d), Path(d), cfg, {"wrap": [{"view": "v0021"}]})
            with self.assertRaises(ValueError):
                stage(Path(d), Path(d), cfg, {"symmetry_sources": ["v0021"]})
            with self.assertRaises(ValueError):
                stage(
                    Path(d),
                    Path(d),
                    cfg,
                    {
                        "extra": ["v0031"],
                        "wrap": [
                            {
                                "view": "v0031",
                                "height": [-1, 1],
                                "longitude": [170, 190],
                                "curves": [],
                            }
                        ],
                    },
                )
            stage(
                Path(d),
                Path(d),
                cfg,
                {
                    "wrap": [
                        {
                            "view": "p1",
                            "height": [-1, 1],
                            "longitude": [170, 190],
                            "source_angles": [-10, 10],
                        }
                    ]
                },
            )
            self.assertEqual(cfg["panel_frames"], [])

    def test_surface_gap_is_continuous(self):
        from surface_color import surface_mix

        p = np.zeros((201, 3), "f")
        p[:, 0] = np.linspace(-1, 1, len(p))
        color = np.column_stack(
            [135 + 45 * p[:, 0], np.full(201, 75), np.full(201, 96)]
        ).astype("f")
        w = np.ones(len(p), "f")
        w[93:108] = 0
        color[w == 0] = 0
        result = surface_mix(p, color, color, w, True)
        np.testing.assert_allclose(result[w > 0], color[w > 0])
        np.testing.assert_allclose(result[:, 1], 75, atol=0.001)
        self.assertLess(abs(result[100, 0] - 135), 2)
        self.assertLess(np.abs(np.diff(result[:, 0])).max(), 4)

    def test_wrapped_longitude(self):
        from guided import rings
        from wrap_texture import strip_xyz

        profile = np.array([[-1, 1], [0, 1], [1, 1]], float)
        body = rings(profile, np.ones(3) * 2, "z")
        xyz = strip_xyz(
            (body,), profile, np.array([0, 90, 180, -180, 360]), np.zeros(5)
        )
        np.testing.assert_allclose(
            xyz, [[0, -1, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, -1, 0]], atol=1e-6
        )

    def test_ring_trim_glare(self):
        from wrap_texture import bands

        z = np.repeat(np.linspace(-1, 1, 32), 12)
        rgb = np.full((len(z), 3), 128.0, dtype="f")
        rgb[::12] = 255
        bands(rgb, z, [{"height": [-1.01, 1.01], "detail": 0.1}])
        self.assertLess(rgb.max(), 132)
        self.assertGreaterEqual(rgb.min(), 127.99)

    def test_three_axis_capture(self):
        # Render exact orthographic ellipses in the normalized sphere frame.
        def frames(radii):
            result = []
            for r in Rotation.from_euler(
                "xy", [[a, b] for a in np.linspace(0, 1.1, 8) for b in (-0.85, 0, 0.85)]
            ).as_matrix():
                projection = r[:2] * radii
                val, vec = np.linalg.eigh(projection @ projection.T)
                axes = (vec * np.sqrt(val)) @ vec.T
                rows = np.linalg.solve(axes, projection)
                result.append(
                    SimpleNamespace(
                        visible=1.0,
                        quality=1.0,
                        axes=axes * 200,
                        R=np.vstack([rows, np.cross(*rows)]),
                    )
                )
            return result

        self.assertIsNone(principal(frames([1.0, 1.0, 0.86])))
        radii, basis = principal(frames([1.27, 1.0, 0.85]))
        np.testing.assert_allclose(radii / radii[1], [1.27, 1.0, 0.85], atol=0.025)
        self.assertAlmostEqual(np.linalg.det(basis), 1.0)

    def test_spot_rotation(self):
        a = lift(np.array([[142, 161], [214, 352], [349, 218]]), 0.21)
        R = Rotation.from_rotvec([0.31, -0.1, 0.22]).as_matrix()
        rotations = candidates(a, (a @ R.T)[[2, 0, 1]])
        self.assertLess(np.linalg.norm(rotations - R, axis=(1, 2)).min(), 1e-6)
        self.assertFalse(len(candidates(a[:1], a[:2])))

    def test_representation_from_shape(self):
        with TemporaryDirectory() as d:
            root = Path(d) / "arbitrary_name"
            root.mkdir()
            for mode in ("radial", "hull", "sweep"):
                frame = np.full((400, 400, 3), 225, np.uint8)
                color = (157, 104, 38)
                if mode == "sweep":
                    cv2.ellipse(frame, (200, 200), (161, 35), -17, 0, 360, color, -1)
                else:
                    cv2.circle(frame, (200, 200), 134, color, -1)
                    if mode == "hull":
                        cv2.circle(frame, (200, 200), 64, (225, 225, 225), -1)
                cv2.imwrite(str(root / "view.png"), frame)
                self.assertEqual(identify(root, ["view.png"])["suggested"], mode)

    def test_sweep_is_closed(self):
        mask = np.zeros((400, 400), np.uint8)
        arc = np.array(
            [[45, 210], [91, 185], [170, 162], [250, 168], [313, 188], [355, 211]]
        )
        cv2.polylines(mask, [arc.astype("int32")], False, 255, 49)
        fitted = seed([initial(mask)])
        surface = mesh(fitted, None, stem=False)[0]
        self.assertTrue(surface.is_volume)
        self.assertEqual(surface.euler_number, 2)

    def test_capture_defaults(self):
        with TemporaryDirectory() as d:
            root = Path(d) / '样品 "A" 01'
            expected = metadata(root)
            self.assertEqual(expected["name"], root.name)
            self.assertEqual(expected["notes"], "宽和高均为估计值。")
            initialize(root)
            path = root / "object.json"
            self.assertEqual(json.loads(path.read_text()), expected)
            custom = '{"name":"自定义","notes":"","height_mm":45}'
            path.write_text(custom)
            initialize(root)
            self.assertEqual(path.read_text(), custom)

    def test_inbox_and_metadata(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            initialize(root)
            self.assertIsNone(metadata(root)["mass_g"])
            values = {
                "name": "测试",
                "width_mm": 44.2,
                "notes": ["记号", "左侧有划痕"],
                "my_field": 3,
            }
            path = root / "object.json"
            path.write_text(json.dumps(values))
            initialize(root)
            self.assertEqual(metadata(root), values)
            for value in ("12g", -30, 0, False, float("nan")):
                path.write_text(json.dumps({"mass_g": value}))
                with self.assertRaises(ValueError):
                    metadata(root)
            (root / "随手拍 01.JPEG").touch()
            (root / "Video.MOV").touch()
            video, images = inventory(root)
            self.assertEqual(video.name, "Video.MOV")
            self.assertEqual(len(images), 1)
            (root / "2.MP4").touch()
            with self.assertRaises(ValueError):
                inventory(root)
            with self.assertRaises(FileExistsError):
                reserve("x", root)

    def test_flat_texture(self):
        frame = np.full((160, 160, 3), 150, np.uint8)
        mask = np.zeros((160, 160), bool)
        mask[25:135, 25:135] = True
        result = metrics(frame, mask, frame, mask)
        self.assertIsNone(result["texture_ncc"])
        self.assertEqual(result["iou"], 1)
        json.dumps(result, allow_nan=False)

    def test_non_red(self):
        for color in [(205, 116, 36), (48, 138, 52), (30, 30, 30)]:
            frame = np.full((400, 400, 3), 220, np.uint8)
            cv2.circle(frame, (200, 200), 137, color, -1)
            mask = mask_for(frame, color_model([frame]))
            self.assertLess(abs(cv2.countNonZero(mask) / (np.pi * 137**2) - 1), 0.02)

    def test_rotation(self):
        observed = lift(np.array([[232, 180], [345, 164], [160, 262], [219, 308]]), 0.2)
        np.testing.assert_allclose(np.linalg.norm(observed, axis=1), 1)
        R = Rotation.from_rotvec([0.02, 0.03, -0.08]).as_matrix()
        estimate, _ = rotation(observed, observed @ R.T)
        np.testing.assert_allclose(estimate, R, atol=1e-7)

    def test_guided_axes(self):
        from guided import controls, prior
        from hull import uv_chart
        from mesh import load_fit

        measurements = {"width_mm": 120, "depth_mm": 62, "height_mm": 24}
        for axis, sections in [
            (
                "z",
                [
                    [-1, 0.96, 0.94, 0.12],
                    [-0.9, 1, 1, 0.12],
                    [0.9, 1, 1, 0.12],
                    [1, 0.94, 0.94, 0.12],
                ],
            ),
            ("x", [[-1, 0.7], [-0.3, 0.8], [0, 1], [1, 0.9]]),
        ]:
            guide = {"axis": axis, "sections": sections}
            body, size = prior(guide, measurements)
            self.assertTrue(body.is_volume)
            np.testing.assert_allclose(body.extents, size)
            np.testing.assert_allclose(controls(body.vertices, size).sum(axis=1), 1)
            cfg = {
                "geometry": "guided",
                "axis_dimensions": True,
                "measurements": measurements,
                "asset_name": "demo",
            }
            data = load_fit(uv_chart(body, "direct"), "direct", None, cfg)
            with TemporaryDirectory() as folder:
                info = save_asset(
                    folder, data, np.ones((64, 128, 3), np.uint8), cfg, glb_only=True
                )
                for k, v in measurements.items():
                    self.assertAlmostEqual(info["dimensions"][k], v)
                if axis == "z":
                    self.assertGreater(info["max_horizontal_width_mm"], 120)

    def test_guard_guided_split(self):
        from guided import validate
        from print_alignment import align_print

        entry = {"pose": [0, 3, 0], "outline": [10, 20, 80, 120]}
        views = [dict(entry, photo=1), dict(entry, frame=10)]
        guide = {"sections": [[-1, 1], [1, 1]], "views": views}
        validate(guide, 1)
        for more in [{"frame": 12}, {"frame": 21}, {"photo": 2}]:
            with self.assertRaises(ValueError):
                validate(dict(guide, views=[*views, entry | more]), 1)
        cfg = {"texture_views": ["p1"], "holdout": ["v0011"]}
        with self.assertRaises(ValueError):
            align_print(None, {}, cfg, None, {"v0011": ["v0010", "v0011"]})

    def test_mirrored_material(self):
        from texture import finish_charts

        colors = np.array([[[30, 70, 210], [220, 150, 90], [0, 0, 0]]], dtype="f")
        xyz = np.array([[[-1, 0, 0], [0.2, 0, 0], [1, 0, 0]]], dtype="f")
        valid = np.ones((1, 3), bool)
        empty = np.array([[False, False, True]])
        filled, fraction = finish_charts(colors, colors, xyz, xyz, valid, empty, [0])
        self.assertAlmostEqual(fraction, 1 / 3)
        self.assertGreater(filled[0, 2, 2], filled[0, 2, 0])

    def test_scale(self):
        data = mesh(np.ones(Surface().size), np.zeros(3), w=32, h=24, stem=False)
        data[0].apply_scale([1, 0.8, 0.6])
        tex = np.full((32, 64, 3), 100, np.uint8)
        with TemporaryDirectory() as d:
            for label, measurement, width in [
                ("width", {"width_mm": 60, "height_mm": 42, "mass_g": 91}, 60),
                ("height", {"height_mm": 42}, 70),
                ("depth", {"depth_mm": 64}, 80),
                ("unscaled", {}, 100),
            ]:
                info = save_asset(
                    Path(d) / label,
                    data,
                    tex,
                    {"asset_name": "测试", "measurements": measurement},
                    glb_only=True,
                )
                self.assertEqual(info["scale_from"], label)
                self.assertAlmostEqual(info["dimensions"]["width_mm"], width)
                self.assertAlmostEqual(info["dimensions"]["height_mm"], width * 0.6)
                self.assertEqual(info["mass_g"], measurement.get("mass_g"))


if __name__ == "__main__":
    unittest.main()
