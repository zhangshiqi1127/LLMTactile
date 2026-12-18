"""Synthetic checks with no captures, videos or model weights."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .contact_fit import (
    Clip,
    combined,
    config,
    errors,
    grouped,
    identify,
    lifted,
    placement,
    z_mm,
)
from .hand_response import calibrate, command_changes, features, train_mask
from .kernel import fast, wrench

BODY = {"mass_kg": 0.14, "nu": 0.40}
PAD = 0.45


def fixture():
    # Opposed jaws with a prescribed rise above the support plane.
    t = np.linspace(0, 0.6, 61)
    cloud = np.zeros((len(t), 2, 1, 3))
    cloud[:, :, :, 2] = 0.23 + np.clip((t - 0.1) * 0.10, 0, 0.04)[:, None, None]
    cloud[:, 0, 0, 0] = -0.029
    cloud[:, 1, 0, 0] = 0.029
    pos = np.array([0.0, 0.0, 0.03])
    return Clip(
        {"group": ["a", 1, 1], "part": "fit"},
        t,
        {"measured": cloud},
        {},
        pos,
        pos,
        np.zeros((len(t), 2)),
        np.ones((len(t), 2), bool),
        np.zeros(len(t)),
        None,
        0.012,
        0.004,
    )


def run_clip(c, mu=0.7, e=4e5):
    cfg = config(c, BODY, mu, e, PAD)
    return fast(c.time, c.paths["measured"], cfg)


class TestContact(unittest.TestCase):
    def test_radius_and_compression(self):
        surface = np.array([[[-0.03, 0, 0.23]], [[0.03, 0, 0.23]]])
        xy, nominal = placement(
            surface, np.ones((2, 1)), np.zeros(2), [60, 60, 60], PAD
        )
        np.testing.assert_allclose(xy, [0, 0, 0.03], atol=1e-7)
        np.testing.assert_allclose(xy, nominal)
        self.assertGreater(
            combined(PAD, 1e5, 0.4, 0.012, 0.03), combined(PAD, 2e5, 0.4, 0.012, 0.03)
        )
        self.assertAlmostEqual(combined(PAD, 1e20, 0.4, 0.012, 0.03), PAD)

    def test_contact_and_gravity(self):
        c = fixture()
        self.assertTrue(lifted(z_mm(run_clip(c, 1.5))))
        self.assertFalse(lifted(z_mm(run_clip(c, 0))))
        c.paths["measured"] *= 3
        resting = run_clip(c)
        self.assertLess(abs(z_mm(resting)[-1]), 0.5)
        np.testing.assert_array_equal(resting[:, 3:], 0)

    def test_slip_cone_and_reset(self):
        c = fixture()
        a = c.paths["measured"][:1].copy()
        a[0, 1, 0, 0] = 1.0
        b = a.copy()
        b[..., 1] += 0.004
        state = np.zeros((1, 9))
        state[0, 2] = 0.23
        memory = np.zeros((1, 3, 6))
        cfg = np.array([config(c, BODY, 0.3, 4e5, PAD)])
        f = wrench(0.001, cfg, state, memory, a, b)
        self.assertGreater(f[0, 6], 0)
        self.assertAlmostEqual(f[0, 1], 0.3 * f[0, 6])
        self.assertTrue(memory.any())
        wrench(0.001, cfg, state, memory, a + 1, b + 1)
        self.assertFalse(memory.any())

    def test_fit_recovers_synthetic_and_excludes_held_out(self):
        c = fixture()
        track = run_clip(c)
        c.observed = z_mm(track)
        c.load = track[:, 3:]
        held = replace(
            c,
            meta={"group": ["a", 1, 2], "part": "check"},
            paths={},
            observed=np.full(len(c.time), 1e5),
        )
        grid = (np.array([1.0e5, 4.0e5, 16.0e5]), np.array([0.10, 0.7]))
        val = identify([c, held], BODY, PAD, *grid)
        self.assertEqual(val, identify([c], BODY, PAD, *grid))
        self.assertEqual((val["mu"], val["E_Pa"]), (0.7, 4.0e5))
        self.assertIsNone(identify([held], BODY, PAD))

    def test_missing_samples(self):
        c = fixture()
        track = run_clip(c)
        c.load = track[:, 3:].copy()
        c.reliable[2:4, 0] = False
        c.load[2:4, 0] = 1e5
        c.load[0, :] = 1e5
        self.assertEqual(errors(c, track, 0.4)[1], 0)
        self.assertFalse(lifted([11, 12, np.nan, 15, 16, 17]))
        self.assertTrue(lifted([np.nan, 11, 11, 11, 11]))

    def test_groups_receive_equal_weight(self):
        c = fixture()
        other = replace(c, meta={"group": ["a", 1, 2]})
        self.assertAlmostEqual(grouped([c, c, other], [2, 4, 9]), 6)

    def test_no_future_commands(self):
        u = np.arange(72).reshape(6, 12).astype(float)
        changed = u.copy()
        changed[4:] *= 100
        np.testing.assert_array_equal(
            command_changes(u)[:4], command_changes(changed)[:4]
        )
        np.testing.assert_array_equal(
            features(u, u)[:4], features(changed, changed)[:4]
        )
        s = SimpleNamespace(
            ep=SimpleNamespace(t=np.arange(15)),
            summary={
                "actions": [{"partition": "check", "frame_start": 5, "frame_end": 8}]
            },
        )
        self.assertFalse(train_mask(s)[2:12].any())
        with self.assertRaises(ValueError):
            calibrate([(None, {"split": "validation"})])

    def test_malformed_arrays(self):
        c = fixture()
        cloud = c.paths["measured"]
        cfg = config(c, BODY, 0.5, 1e5, PAD)
        for t, f in [
            (c.time[::-1], cloud),
            (c.time, cloud[:, :, :0]),
            (c.time, cloud[:, :1]),
        ]:
            with self.assertRaises(ValueError):
                fast(t, f, cfg)


if __name__ == "__main__":
    unittest.main()
