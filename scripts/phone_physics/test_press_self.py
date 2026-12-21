"""No external captures needed. Exercise the split, units and ambiguity checks."""

import unittest
from unittest.mock import patch

import numpy as np

from . import press_self as ps
from .press import new_config


def cycle(stiffness=0.5, peak=4.0, number=1):
    f = np.linspace(0.0, peak, 41)
    return {
        "episode": number,
        "cycle": 1,
        "rotation": np.eye(3).tolist(),
        "xy": np.c_[100 + f / stiffness, f].tolist(),
        "zero_std_N": 0.02,
    }


def group(*items):
    return {
        "name": "test_object",
        "nu_assumed": 0.4,
        "radius_mm": 10.0,
        "cycles": list(items),
    }


class SelfPressTests(unittest.TestCase):
    def test_only_current_config_and_explicit_names(self):
        meta = {"features": {"observation.images.cam_left": {"shape": [360, 640, 3]}}}
        with patch("scripts.phone_physics.press.read", side_effect=AssertionError):
            cfg = new_config("tmp_synthetic", meta, {1: 80, 2: 150}, ["a", "a"])
        self.assertEqual(cfg["mode"], "object_press")
        self.assertNotIn("reference", cfg)
        self.assertEqual(cfg["roi"], [0, 0, 640, 360])
        self.assertEqual([c["name"] for c in cfg["episodes"]], ["a", "a"])
        with self.assertRaises(ValueError):
            new_config("tmp_synthetic", meta, {1: 10, 2: 50}, ["a"])

    def test_short_soft_load_and_units(self):
        fit = ps.learn([cycle(), cycle()])
        self.assertAlmostEqual(fit["preload_N"], 1.0)
        self.assertAlmostEqual(fit["grid_mm"][-1], 6.0)
        self.assertAlmostEqual(fit["secant_N_mm"], 0.5)
        self.assertAlmostEqual(ps.score(fit, cycle())["mae_N"]["mean_N"], 0.0)

    def test_heldout_does_not_define_range_or_fit(self):
        a, n = ps.fit_group([cycle(), cycle(0.6), cycle(0.8, 2.0)])
        b, _ = ps.fit_group([cycle(), cycle(0.6), cycle(0.2, 10.0)])
        self.assertEqual(a, b)
        self.assertEqual(n, 2)
        test = ps.score(a, cycle(0.8, 2.0))
        self.assertLess(test["grid_coverage"], 0.4)
        self.assertLessEqual(max(test["measured_N"]), 2.0)
        with self.assertRaises(ValueError):
            ps.score(a, cycle(1.0, 0.6))

    @patch.object(ps, "geometry", side_effect=ValueError("missing"))
    def test_single_and_missing_mesh(self, _):
        r = ps.analyze(group(cycle()), {})
        self.assertEqual(r["summary"]["train_cycles"], 1)
        self.assertIsNone(r["summary"]["test_mae_N"])
        self.assertIsNone(r["summary"]["E_Pa"])
        self.assertNotIn("model", r)
        self.assertTrue(r["response"]["mean_N"])

    @patch.object(ps, "geometry", side_effect=ValueError("missing"))
    def test_invalid_final_cycle_does_not_resplit(self, _):
        r = ps.analyze(
            group(cycle(), cycle(), {"episode": 3, "cycle": 1, "excluded": "unloaded"}),
            {},
        )
        self.assertEqual(r["summary"]["train_cycles"], 2)
        self.assertIsNone(r["summary"]["test_mae_N"])
        self.assertEqual(r["cycles"][-1]["role"], "test")

    def test_passive_series_does_not_identify_material(self):
        # A 0.5 N/mm response can be explained by a 1 N/mm object in
        # series with a 1 N/mm hand, or a 2 N/mm object with a softer hand.
        model = {"nu": 0.4, "curve": [[1, 1], [20, 20]]}
        result = ps.profile(model, ps.learn([cycle(), cycle()]))
        self.assertAlmostEqual(result["rigid_tip_proxy_Pa"] / 1e6, 0.5, delta=0.01)
        self.assertTrue(result["reaches_upper_limit"])
        prof = np.array(result["profile_Pa_N_mm_mm"])
        self.assertLess(prof[prof[:, 0] > 1e6, 1].max(), 1e-8)
        self.assertGreater(prof[prof[:, 0] < 0.4e6, 1].min(), 0.1)

    def test_insufficient_signal(self):
        with self.assertRaises(ValueError):
            ps.learn([cycle(1.0, 0.4)])

    def test_batch_separates_objects_and_speeds(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        cfg = new_config(
            "tmp_batch",
            {"features": {"observation.images.cam_front": {"shape": [6, 6, 3]}}},
            {1: 3, 2: 3, 3: 3, 4: 3},
            ["a", "b", "a", "a"],
        )
        traces = [
            SimpleNamespace(
                meta={"cycle_starts_s": [0.0], "episode": i},
                clip="x",
                radii=[0.01],
                ft=np.arange(3.0),
                wt=np.arange(3.0),
                moves=[
                    {"event": "e", "step_mm": 2.0, "speed_mm_s": 8 if i != 4 else 4}
                ],
            )
            for i in range(1, 5)
        ]
        observations = [
            dict(
                cycle(number=i, stiffness=1 if i == 2 else 0.5), start_s=0.0, end_s=2.0
            )
            for i in range(1, 5)
        ]
        with (
            TemporaryDirectory() as tmp,
            patch.object(ps, "capture", side_effect=traces),
            patch.object(ps, "extract", side_effect=observations),
            patch.object(
                ps, "video", return_value=(np.zeros((3, 6, 6, 3), np.uint8), None)
            ),
            patch.object(ps, "asset"),
            patch.object(ps, "resolve", side_effect=lambda n: n),
            patch.object(ps, "reserve", return_value=Path(tmp)),
        ):
            out = ps.run(
                None,
                None,
                {i: 3 for i in range(1, 5)},
                cfg,
                {"results": [], "hashes": {}},
                None,
            )
            rows = ps.read(out / "estimates.json")["results"]
            self.assertEqual(
                [(r["name"], r["rate_mm_s"]) for r in rows],
                [("a", 8), ("b", 8), ("a", 4)],
            )
            self.assertEqual([c["episode"] for c in rows[0]["cycles"]], [1, 3])
            self.assertAlmostEqual(rows[0]["summary"]["test_mae_N"], 0.0)
            self.assertIsNone(rows[2]["summary"]["test_mae_N"])
            self.assertAlmostEqual(rows[1]["summary"]["secant_N_mm"], 1.0)
