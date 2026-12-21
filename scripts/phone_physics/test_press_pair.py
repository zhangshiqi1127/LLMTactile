"""Controls for repeated presses, contact gradients and blind prediction."""

import unittest

import numpy as np

from .press import intervals
from .press_fem import energy
from .press_pair import (
    GRID,
    MODULI,
    branch,
    compare,
    estimate,
    extra_travel,
    predict,
    sample,
)


class PairTests(unittest.TestCase):
    def test_cycles_and_continuous_move(self):
        labels = [
            "baseline",
            "hold_e",
            "release",
            "e",
            "finished",
            "q",
            "finished",
            "e",
            "finished",
            "e",
            "halt",
        ]
        moves = [
            {"event": l, "monotonic_ns": i * 10**9, "pose": [0, 0, 0.3]}
            for i, l in enumerate(labels)
        ]
        with self.assertRaises(ValueError):
            intervals(moves, 0, 10.0)
        cuts, _, pending = intervals(moves, 0, 10.0, multi=True)
        self.assertEqual([r[0] for r in cuts], ["e", "q", "e"])
        self.assertEqual(pending, "halt")

    def test_series_inverse(self):
        curve = [[5, 50], [10, 100], [15, 150]]
        e = MODULI[182]
        ref = [[0.0, 2.0], [3.0, 5.0], [5.0, 5.0], [7.0, 9.0]]
        pred = predict(curve, e, ref)
        self.assertIsNotNone(pred)
        plateau = 3 + 3 / (10 * e)
        q = np.array([plateau, plateau + 1, plateau + 2])
        np.testing.assert_allclose(predict(curve, e, ref, q), 5.0)
        self.assertIsNone(predict(curve, e, ref, np.array([30.0])))
        self.assertIsNone(predict(curve, 0.001))
        fit = estimate(curve, np.stack([pred, pred]), ref)
        self.assertAlmostEqual(fit["E_candidate_Pa"], 1e6 * e)

    def test_heldout_does_not_change_modulus(self):
        curve = [[5, 50], [10, 100], [15, 150]]
        ref = {"motion": branch([0, 3, 6], [1, 5, 9])}
        rows = [{"motion": branch([0, 6, 12], [1, 5, 9])} for _ in range(3)]
        a = compare(curve, rows, ref)
        rows[-1]["motion"] = branch([0, 10, 20], [1, 5, 9])
        b = compare(curve, rows, ref)
        self.assertEqual(a["E_candidate_Pa"], b["E_candidate_Pa"])
        self.assertNotAlmostEqual(a["test_mae_N"], b["test_mae_N"])

    def test_travel_and_no_extrapolation(self):
        ref = branch([100, 101, 102, 107], [1, 2, 6, 8])
        sample_curve = branch([40, 41, 46, 49], [1, 2, 6, 8])
        self.assertEqual(extra_travel(sample_curve, ref, 6.0), 4.0)
        self.assertEqual(extra_travel(sample_curve, ref, 8.0), 2.0)
        self.assertEqual(len(sample(sample_curve)), len(GRID))
        with self.assertRaises(ValueError):
            sample(ref)
        with self.assertRaises(ValueError):
            branch([1, 2, 3], [1, 3, 7])

    def test_nonlinear_gradient_including_both_contacts(self):
        x = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.1, 1.0, 0.0], [0.2, 0.1, 1.0]]
        )
        t = np.array([[0, 1, 2, 3]])
        inv = np.linalg.inv(x[1:] - x[0]).T.copy()[None]
        tri = np.array([[0, 1, 2], [1, 2, 3]])
        bary = np.array([[1 / 3] * 3])

        def fun(p):
            return energy(
                p,
                t,
                inv,
                np.array([1 / 6]),
                0.4,
                0.7,
                tri,
                bary,
                np.ones((2, 1)),
                1.0,
                np.array([0.4, 0.25, 1.1]),
                3.0,
            )

        x[:, 2] -= 0.04
        x[2, 0] += 0.07
        _, g, top, bottom, j = fun(x)
        self.assertTrue(min(top, bottom, j) > 0)
        self.assertAlmostEqual(g[:, 2].sum(), top - bottom)
        for i, p in enumerate(np.eye(x.size).reshape(-1, *x.shape)):
            grad = (fun(x + p * 1e-6)[0] - fun(x - p * 1e-6)[0]) / 2e-6
            self.assertAlmostEqual(grad, g.flat[i], places=6)

    def test_reversal_perturbs_both_force_zeros(self):
        from .press_pair import reversal_check

        def stops(x):
            return [
                {
                    "time_s": i,
                    "cycle": 1,
                    "phase": "load",
                    "status": "used",
                    "Fz_N": f,
                    "tip_mm": d,
                }
                for i, (f, d) in enumerate(zip([1.0, 3.0, 5.0, 6.0, 6.1, 9.0], x))
            ]

        cycle = {"zero_std_N": 0.05, "cycle": 1, "end_s": 6.0}
        ref = {
            "summary": cycle,
            "observed": cycle,
            "steps": stops([0.0, 1.0, 2.0, 3.0, 7.0, 9.0]),
        }
        test = reversal_check(stops([0.0, 1.0, 4.0, 8.0, 8.1, 10.0]), cycle, ref)
        self.assertEqual(test["n"], 9)
        self.assertGreater(test["min_drop_mm"], 1.0)
