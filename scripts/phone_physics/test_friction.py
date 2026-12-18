"""Offline controls for the high-frequency XHand estimator."""

import unittest

import numpy as np

from .friction_fit import analyze, paired_check, series, slope
from .friction_video import motion
from .friction_zero import audit


class SlidingTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(0, 10, 0.005)
        self.ft = self.t[::13]
        self.motion = np.zeros(len(self.ft))
        self.force = np.zeros((len(self.t), 3))
        self.raw = np.zeros((len(self.t), 120, 3))
        self.axes = np.tile([0.0, 0.0, 1.0], (len(self.t), 1))
        self.mu = 0.67
        for k in range(4):
            a = 1 + 2 * k
            sign = (-1) ** k
            mask = (self.t >= a) & (self.t < a + 1.6)
            self.raw[mask, :8, 2] = 1
            self.force[mask, 2] = np.linspace(1, 4, mask.sum())
            self.force[mask, 1] = sign * self.mu * self.force[mask, 2]
            self.motion[(self.ft > a + 0.15) & (self.ft < a + 1.45)] = sign * 1.25

    def trial(self):
        return series(self.t, self.force, self.raw, self.axes, [0, 10])

    def test_variable_normal_and_reversals(self):
        data = self.trial()
        s, rows = analyze(data, self.ft, self.motion)
        self.assertEqual(s["n_passes"], 4)
        self.assertAlmostEqual(s["mu_k_proxy"], self.mu)
        self.assertAlmostEqual(s["loo_error"], 0)
        self.assertEqual(s["status"], "repeatable_proxy")
        self.assertIsNone(s["mu_s"])
        self.assertIsNone(s["mu_k"])
        pairs = paired_check(rows, data, self.raw[:, :, 2], np.zeros((120, 3)))
        self.assertEqual(len(pairs), 3)
        self.assertAlmostEqual(pairs[0]["angle_proxy"], self.mu)
        self.raw[self.t > 2.7, :, :] = 0
        self.raw[self.t > 2.7, 8:12, 2] = 1
        xyz = np.zeros((120, 3))
        xyz[8:12, 1] = 5
        self.assertIsNone(
            paired_check(rows, data, self.raw[:, :, 2], xyz)[0]["angle_proxy"]
        )

    def test_tactile_without_motion_rejected(self):
        for fill in (0, np.nan):
            s, _ = analyze(self.trial(), self.ft, np.full_like(self.ft, fill))
            self.assertEqual(s["n_passes"], 0)
            self.assertIsNone(s["mu_k_proxy"])

    def test_repeated_reads_and_saturation(self):
        self.force[self.force[:, 2] > 0] = [0.0, 1.0, 2.0]
        self.assertEqual(analyze(self.trial(), self.ft, self.motion)[0]["n_passes"], 0)
        self.raw[:, 0, 2] = 255
        self.assertFalse(self.trial()["loaded"].any())

    def test_late_offset_does_not_veto_completed_passes(self):
        self.force[-200:, 2] = 2.6
        self.raw[-200:, :6, 2] = 3
        result, _ = analyze(self.trial(), self.ft, self.motion)
        self.assertEqual(result["status"], "repeatable_proxy")
        self.assertEqual(result["n_passes"], 4)
        self.assertAlmostEqual(result["mu_k_proxy"], self.mu)
        self.assertIsNone(result["mu_k"])
        self.assertAlmostEqual(result["zero_audit"]["tail_from_s"], 9.0)
        self.assertFalse(result["zero_audit"]["tail_confirmed"])
        self.force[:200, 2] = 2.6
        with self.assertRaises(ValueError):
            self.trial()

    def test_unresolved_contact_only_discards_connected_pass(self):
        self.force[self.t >= 8.6, 2] = 2.6
        self.raw[self.t >= 8.6, :6, 2] = 2
        baseline = audit(self.t, self.force, self.raw, [[9, 9.95]])
        data = series(
            self.t, self.force, self.raw, self.axes, [0, 10], baseline=baseline
        )
        s, rows = analyze(data, self.ft, self.motion)
        self.assertTrue(s["zero_audit"]["tail_confirmed"])
        self.assertEqual(s["n_passes"], 3)
        self.assertAlmostEqual(s["mu_k_proxy"], self.mu)
        self.assertTrue(all(e["end_s"] < 7 for e in rows))
        self.assertTrue(
            np.array_equal(baseline["force"][self.t < 7], self.force[self.t < 7])
        )

    def test_same_offset_before_and_after_trial_recovers_light_load(self):
        # A known, constant 3-axis offset and a ghost pressure patch.
        biased = self.force + [0.5, -0.4, 2.6]
        raw = self.raw.copy()
        raw[:, 20:25, 2] += 4
        ref = audit(self.t, biased, raw, [[0, 0.9], [9, 9.95]])
        self.assertEqual(len(ref["info"]["compensated_s"]), 1)
        self.assertAlmostEqual(ref["info"]["unloaded"][1]["check_abs_z_median_N"], 0.0)
        mask = (self.t > 1) & (self.t < 8.9)
        np.testing.assert_allclose(ref["force"][mask], self.force[mask], atol=1.0e-12)
        np.testing.assert_allclose(ref["pressure"][mask], self.raw[mask, :, 2])
        s, _ = analyze(
            series(self.t, biased, raw, self.axes, [0, 10], baseline=ref),
            self.ft,
            self.motion,
        )
        self.assertEqual(s["n_passes"], 4)
        self.assertAlmostEqual(s["mu_k_proxy"], self.mu)
        raw[self.t >= 9, 20:25, 2] = 0
        raw[self.t >= 9, 40:45, 2] = 4
        bad = audit(self.t, biased, raw, [[0, 0.9], [9, 9.95]])
        self.assertFalse(bad["info"]["compensated_s"])
        self.assertTrue(bad["blocked"][mask].all())

    def test_mid_record_residual_is_local(self):
        residual = (self.t >= 3) & (self.t < 4.65)
        self.force[residual, 2] += 2.0
        self.raw[residual, 10:16, 2] = 2
        ref = audit(self.t, self.force, self.raw, [[4.05, 4.63]])
        self.assertTrue(ref["blocked"][residual].all())
        self.assertFalse(ref["blocked"][self.t >= 5].any())
        self.assertFalse(ref["blocked"][self.t < 2.55].any())
        self.assertFalse(ref["info"]["compensated_s"])

    def test_short_tail_does_not_crash_or_veto(self):
        self.force[-145:-46, 2] = 1.0
        s, _ = analyze(self.trial(), self.ft, self.motion)
        self.assertEqual(s["n_passes"], 4)

    def test_invalid_reference_intervals(self):
        for bounds in ([[5, 4]], [[6, 7], [4, 5]], [[3, 3.1]], [[9, 12]]):
            with self.assertRaises(ValueError):
                audit(self.t, self.force, self.raw, bounds)

    def test_direction_gap_and_robustness(self):
        self.force[self.force[:, 1] < 0, 1] *= 2
        s, _ = analyze(self.trial(), self.ft, self.motion)
        self.assertEqual(s["status"], "unstable")
        self.assertIn("往返差异大", s["issues"])
        self.assertAlmostEqual(slope(np.ones(9), np.array([0.6] * 8 + [15.0])), 0.6)

    def test_relative_flow_and_reused_frames(self):
        rng = np.random.default_rng(12)
        base = rng.integers(0, 256, (84, 140, 3), dtype=np.uint8)
        views = {
            "index": {
                "finger_box": [18, 22, 48, 55],
                "object_box": [89, 22, 119, 55],
                "axis": [1, 0],
            }
        }
        frames = np.stack([np.roll(base, k, axis=1) for k in range(5)])
        reused = np.zeros(5, bool)
        common = motion(frames, np.zeros(4, int), views, reused)["index"]
        self.assertLess(np.max(abs(common[1:4])), 0.15)
        for k, frame in enumerate(frames):
            frame[:, 70:] = np.roll(frame[:, 70:], k, axis=1)
        reused[-1] = True
        relative = motion(frames, np.zeros(4, int), views, reused)["index"]
        self.assertAlmostEqual(relative[1], 2.0, delta=0.2)
        self.assertTrue(np.isnan(relative[-2]))
