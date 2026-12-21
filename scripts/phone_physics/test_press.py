"""Unit controls for dedicated, single-cycle hold tests."""

import unittest

import numpy as np

from .press import intervals
from .press_fit import contact_path, fit, model, modulus, predict


class PressTests(unittest.TestCase):
    def test_finished_only(self):
        moves = [
            {
                "event": v,
                "monotonic_ns": j * 10**9,
                "pose": [0, 0, 0.2 if j < 2 else 0.198],
            }
            for j, v in enumerate(("baseline", "e", "finished", "q"))
        ]
        spans, t, pending = intervals(moves, 0, 4.0)
        self.assertEqual(len(spans), 1)
        self.assertEqual((t, pending), (1.0, "q"))
        self.assertAlmostEqual(spans[0][-1], 2.0)
        with self.assertRaises(ValueError):
            intervals(moves + [{"event": "e", "monotonic_ns": 4 * 10**9}], 0, 5.0)

    def test_preload_eliminates_unknown_depth(self):
        radius = np.array([0.009, 0.011])
        nu = 0.35
        expected = 42000.0
        beta = (expected / (1 - nu**2) * 4 / 3 * np.sqrt(radius).sum()) ** (
            2 / 3
        ) / 1000
        d = np.arange(-3.0, 15.0)
        load = predict(d, 1.0, beta, 1.5)
        m = model(load, d + 23.0, 1.0, 8.0, 1.5)
        self.assertAlmostEqual(modulus(m["beta"], radius, nu), expected, places=3)
        self.assertAlmostEqual(m["x0_mm"], 23.0)
        self.assertNotEqual(modulus(m["beta"], radius, 0.2), expected)

    def test_area_path(self):
        x = np.array([[0, 0], [1, 2], [3, 3]])
        # fixed 1 mm and 2 mm equivalent patch radii
        path = contact_path(x, np.tile([1, 4], (3, 1)), np.array([np.pi, np.pi]))
        np.testing.assert_allclose(path, [0.0, 10.0, 18.0])

    def test_no_heldout_force_or_release_leakage(self):
        def simulate(extra, offset):
            steps = []
            for j in list(range(-8, 15)) + [12, 10, 8, 6, 4, 2]:
                load = len(steps) < 23
                force = max(j, 0.0) if load else 0.4 * j
                if not load or j > 8:
                    force += extra
                steps.append(
                    {
                        "phase": "load" if load else "release",
                        "arm_mm": j * 1.5,
                        "finger_mm": [j],
                        "tip_mm": j,
                        "wrist_N": [0, 0, force + offset],
                        "taxels": [0, 5, 0, 0, 0],
                    }
                )
            return fit(
                steps,
                np.array([0, 0, offset]),
                np.array([0.01]),
                0.4,
                [1],
                np.array([6.0]),
            )

        a, b = simulate(0.0, 0.0), simulate(4.0, 0.8)
        self.assertAlmostEqual(a["E_proxy_Pa"], b["E_proxy_Pa"])
        self.assertAlmostEqual(a["area_E_proxy_Pa"], b["area_E_proxy_Pa"])
        self.assertAlmostEqual(a["k_tip_N_mm"], 1.0)
        self.assertAlmostEqual(a["k_arm_N_mm"], 2 / 3)
        self.assertAlmostEqual(a["interpolation"]["lookup_mae_N"], 0.0)
        self.assertIsNone(a["nu"])
        self.assertIsNone(a["E_Pa"])
        self.assertNotAlmostEqual(
            a["models"]["tip_hertz"]["late_mae_N"],
            b["models"]["tip_hertz"]["late_mae_N"],
        )

    def test_inadequate_load_rejected(self):
        with self.assertRaises(ValueError):
            model(np.zeros(12), np.arange(12), 1.0, 8.0, 1.5)
