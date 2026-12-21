"""Offline tests of hard-plane calibration exclusions and units."""

import unittest

import numpy as np

from .press import intervals
from .press_reference import classify, lookup, response, sustained


class ReferenceTests(unittest.TestCase):
    def test_halt_cannot_create_a_stop(self):
        moves = [
            {
                "monotonic_ns": i * 1_000_000_000,
                "event": label,
                "pose": [0, 0, 0.2 - 0.001 * i],
            }
            for i, label in enumerate(["baseline", "e", "finished", "e", "halt"])
        ]
        stops, _, pending = intervals(moves, 0, 4.0)
        self.assertEqual(pending, "halt")
        self.assertEqual(len(stops), 1)
        self.assertAlmostEqual(stops[0][-1], 2.0)
        with self.assertRaises(ValueError):
            intervals(moves + [{"monotonic_ns": 5_000_000_000, "event": "e"}], 0, 6.0)

    def test_response_is_relative_to_preload(self):
        steps = [
            {"Fz_N": f, "tip_mm": 100 + f / 2, "arm_mm": 45 + f}
            for f in [1.0, 2.5, 4.0, 6.0, 7.0, 9.0, 10.0]
        ]
        result = response(steps, 0.1)
        self.assertAlmostEqual(result["tip_2_to_8_mm"], 3.0)
        self.assertAlmostEqual(result["tip_secant_N_mm"], 2.0)
        self.assertAlmostEqual(result["arm_2_to_8_mm"], 6.0)
        self.assertAlmostEqual(result["lookup_loo_mae_mm"], 0.0)
        self.assertEqual(result["loo_n"], 5)
        with self.assertRaises(ValueError):
            response(steps[:-2])
        with self.assertRaises(ValueError):
            response(steps[1:])

    def test_repeated_loads_do_not_create_duplicate_knots(self):
        x, y = lookup(
            np.array([1.0, 2.0, 2.0, 3.0, 4.0]), np.array([0.0, 3.0, 4.0, 3.0, 6.0])
        )
        np.testing.assert_array_equal(x, [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(y, [0.0, 10 / 3, 10 / 3, 6.0])

    def test_force_without_touch_and_clipped_data(self):
        step = {
            "phase": "load",
            "next_s": 10.0,
            "time_s": 9.9,
            "Fz_N": 3.0,
            "taxels": [0, 8, 0, 0, 0],
            "tactile_z_N": [0, 0.6, 0, 0, 0],
        }
        limits = {"rise_s": 8.0, "touch_s": 8.5, "clip_s": None, "other_s": None}
        self.assertEqual(classify(step, limits, 1), "used")
        for changes, expected in [
            ({"touch_s": 10.5}, "unconfirmed"),
            ({"rise_s": 11.0}, "free"),
            ({"clip_s": 9.95}, "clipped"),
            ({"other_s": 8.7}, "other"),
        ]:
            self.assertEqual(classify(step, {**limits, **changes}, 1), expected)
        step["taxels"][4] = 5
        self.assertEqual(classify(step, limits, 1), "other")
        step["phase"] = "release"
        self.assertEqual(classify(step, limits, 1), "release")

    def test_sustained_signal_breaks_at_gap(self):
        self.assertIsNone(sustained(np.array([0.0, 0.01, 0.2, 0.21]), np.ones(4, bool)))
        self.assertAlmostEqual(
            sustained(np.arange(20) * 0.01, np.arange(20) >= 5), 0.05
        )
