"""Checks for the development split, causal command replay and finite effort."""

import unittest
from dataclasses import replace

import numpy as np

from .contact_fit import config, lifted, z_mm
from .drive_search import rows
from .grip_drive import aperture, command_path, effort
from .kernel import fast, wrench
from .test_contact import BODY, PAD, fixture


class DriveTests(unittest.TestCase):
    def test_local_derivative(self):
        q = np.array(
            [[0.72, 0.32, 1.12, 0.04, 0.65, 1.28, 0.4, 0.3, 0.0, 0.0, 0.0, 0.0]]
        )
        for pair in ([0, 1], [0, 2]):
            _, grad = aperture(q, pair)
            eps = 1.0e-6
            h = np.eye(12) * eps
            numeric = (aperture(q + h, pair)[0] - aperture(q - h, pair)[0]) / (2 * eps)
            np.testing.assert_allclose(grad[0], numeric, atol=1e-4)

    def test_no_future_or_noninitial_state(self):
        q = np.tile(
            [0.7, 0.3, 1.1, 0.03, 0.61, 1.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (10, 1)
        )
        free = q.copy()
        free[2:, 4] += 0.07

        def run(q, free):
            command = command_path(
                q,
                free,
                [0, 1],
                np.array([1, 2]),
                0.5,
                0.12,
                0.25,
                1.0,
                np.arange(10) / 15,
                0.14,
                0.8,
            )
            f = effort(
                command,
                free,
                [0, 1],
                {"reserve_N": 0.5, "gain_ratio": 1.0, "gain_N_mm": 0.12},
            )
            return np.c_[command, f]

        base = run(q, free)
        np.testing.assert_allclose(base[0, :12], q[0])
        q[5:, 1] += 0.08
        free[5:, 2] += 0.2
        np.testing.assert_allclose(base[:5], run(q, free)[:5])

    def test_validation_excluded(self):
        c = fixture()
        p = {
            "split": "fit",
            "name": "x",
            "prior": {"friction": 0.5, "E_Pa": 1e6},
            "estimated": BODY,
        }
        held = replace(c, meta={"part": "check"})
        keep = rows([(None, p, [c, held], None)], PAD)
        self.assertEqual(len(keep), 1)
        self.assertIs(keep[0][0], c)
        with self.assertRaises(ValueError):
            rows([(None, dict(p, split="validation"), [c], None)], PAD)

    def test_physical_limit_applied_not_output_clipping(self):
        c = fixture()
        cfg = config(c, BODY, 1.5, 4e5, PAD)
        cloud = c.paths["measured"]
        base = fast(c.time, cloud, cfg)
        weak = fast(c.time, cloud, cfg, np.full(len(c.time), 0.1))
        self.assertTrue(lifted(z_mm(base)))
        self.assertFalse(lifted(z_mm(weak)))
        self.assertLessEqual(weak[:, 3:].max(), 0.100001)
        no_touch = fast(c.time, cloud * 3, cfg, np.full(len(c.time), 5.0))
        self.assertEqual(no_touch[:, 3:].max(), 0.0)
        np.testing.assert_array_equal(
            fast(c.time, cloud, cfg, -np.ones(len(c.time))), base
        )
        for invalid in (
            np.ones(4),
            np.full(len(c.time), np.nan),
            np.linspace(-1, 0, len(c.time)),
        ):
            with self.assertRaises(ValueError):
                fast(c.time, cloud, cfg, invalid)

    def test_batched_matches_first_step(self):
        c = fixture()
        cfg = config(c, BODY, 0.5, 4e5, PAD)
        ts = np.array([0, 0.001])
        a = c.paths["measured"][:2].copy()
        a[1, ..., 2] += 0.00001
        state = np.zeros((2, 9))
        state[:, 2] = 0.23
        limit = np.array([-1.0, 0.5])
        result = wrench(
            0.001,
            np.tile(cfg, (2, 1)),
            state,
            np.zeros((2, 3, 6)),
            np.repeat(a[:1], 2, axis=0),
            np.repeat(a[1:], 2, axis=0),
            limit,
        )
        for i, v in enumerate(limit):
            t = fast(ts, a, cfg, np.full(2, v))
            np.testing.assert_allclose(result[i, 6:], t[1, 3:], atol=1.0e-8)


if __name__ == "__main__":
    unittest.main()
