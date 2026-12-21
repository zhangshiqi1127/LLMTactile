"""Offline controls for the high-frequency XHand estimator."""

import unittest

import numpy as np

from .friction_fit import (
    analyze,
    direction_test,
    grouped_pairs,
    matched_pairs,
    paired_check,
    series,
    slope,
)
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

    def test_matching_no_reuse_or_residual(self):
        data = self.trial()
        _, rows = analyze(data, self.ft, self.motion)
        xyz = np.zeros((120, 3))
        args = data, self.raw[:, :, 2], xyz
        pairs = matched_pairs(rows, *args)
        self.assertEqual(len(pairs), 2)
        self.assertAlmostEqual(pairs[0]["angle_proxy"], self.mu)
        rows[0]["residual_overlap"] = 0.8
        self.assertEqual(len(matched_pairs(rows, *args)), 1)
        rows[2]["residual_overlap"] = 1.0
        self.assertFalse(matched_pairs(rows, *args))

    def test_asymmetry_and_no_self_prediction(self):
        rows = [
            {"reason": "", "start_s": j, "direction": (-1) ** j, "ratio": 0.5 + j % 2}
            for j in range(6)
        ]
        s = direction_test(rows)
        self.assertGreater(s["pooled_error"], s["direction_error"])
        rows[0]["ratio"] = 2.5
        self.assertEqual(direction_test(rows)["folds"][0]["by_direction"], 0.5)
        rows[1]["residual_overlap"] = 0.72
        self.assertIsNone(direction_test(rows)["direction_error"])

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

    def test_later_residual_same_patch_after_recovery(self):
        # Late offset at the SAME taxels must not veto a completed contact.
        self.force[self.t >= 9, 2] = 2.6
        self.raw[self.t >= 9, :8, 2] = 2
        baseline = audit(self.t, self.force, self.raw, [[0, 0.8], [9.1, 9.95]])
        data = series(
            self.t, self.force, self.raw, self.axes, [0, 10], baseline=baseline
        )
        summary, rows = analyze(data, self.ft, self.motion)
        self.assertTrue(
            all(r["residual_overlap"] == 1 and r["tail_separated"] for r in rows)
        )
        self.assertEqual(direction_test(rows)["clean_passes"], 4)
        self.assertEqual(summary["status"], "repeatable_proxy")
        self.assertTrue(baseline["blocked"][self.t >= 9].all())
        self.assertEqual(
            len(matched_pairs(rows, data, baseline["pressure"], np.zeros((120, 3)))), 2
        )
        # Four one-way contacts are not two complete round trips.
        check = grouped_pairs(rows, data, baseline["pressure"], np.zeros((120, 3)))
        self.assertEqual(check["paired_groups"], 0)
        self.assertIsNone(check["group_proxy"])

    def test_short_dip_or_gap_cannot_clear_residual(self):
        m = self.t >= 8.6
        self.raw[m, :8, 2] = 2
        self.force[m, 2] = 2.6
        dip = (self.t > 8.8) & (self.t < 8.94)
        self.force[dip] = 0
        self.raw[dip] = 0
        ref = audit(self.t, self.force, self.raw, [[9, 9.95]])
        self.assertTrue(ref["blocked"][self.t >= 7].all())
        keep = (self.t <= 8.93) | (self.t >= 9.02)
        self.force[(self.t >= 9.02) & (self.t < 9.12)] = 0
        self.raw[(self.t >= 9.02) & (self.t < 9.12)] = 0
        ref = audit(self.t[keep], self.force[keep], self.raw[keep], [[9.2, 9.95]])
        self.assertTrue(ref["blocked"][self.t[keep] >= 7].all())

    def test_real_roundtrips_group_votes_and_no_self_prediction(self):
        # Four variable-load contacts, reversed shear and image motion in each.
        for k in range(4):
            a = 1 + 2 * k
            slope_k = 0.9 if k == 0 else 0.65
            active = (self.t >= a) & (self.t < a + 1.6)
            self.force[active, 2] = 2 + 0.1 * np.sin(21 * self.t[active])
            self.force[active, 1] = (
                np.where(self.t[active] < a + 0.8, 1, -1)
                * slope_k
                * self.force[active, 2]
            )
            selected = (self.ft > a + 0.15) & (self.ft < a + 1.45)
            self.motion[selected] = np.where(self.ft[selected] < a + 0.8, 1, -1) * 1.25
        data = self.trial()
        _, rows = analyze(data, self.ft, self.motion)
        g = grouped_pairs(rows, data, self.raw[:, :, 2], np.zeros((120, 3)))
        self.assertEqual(g["paired_groups"], 4)
        self.assertAlmostEqual(g["group_proxy"], 0.65)
        self.assertAlmostEqual(g["group_loo"], 0.0)
        self.assertAlmostEqual(g["groups"][0]["loo_prediction"], 0.65)
        self.assertGreater(g["groups"][0]["loo_error"], 0.25)
        for block in g["groups"]:
            self.assertEqual(len(block["pairs"]), 1)
            self.assertEqual(
                block["pairs"][0]["forward_group"], block["pairs"][0]["reverse_group"]
            )
        small = grouped_pairs(rows[:4], data, self.raw[:, :, 2], np.zeros((120, 3)))
        self.assertIsNone(small["group_proxy"])

    def test_separate_group_after_manual_reset(self):
        # Old bias on both sides is insufficient if the readings zeroed in between.
        biased = self.force + [0, 0, 1.0]
        raw = self.raw.copy()
        raw[:, 10:18, 2] += 2
        dip = (self.t >= 4.6) & (self.t < 5.0)
        raw[dip] = 0
        biased[dip] = 0
        ref = audit(self.t, biased, raw, [[0, 0.9], [9, 9.95]])
        self.assertFalse(ref["info"]["compensated_s"])

    def test_one_name_per_episode(self):
        from .friction import template

        cfg = template("trial", {2: 90, 1: 100}, ["A", "B"])
        self.assertEqual([r["name"] for r in cfg["episodes"]], ["A", "B"])
        self.assertEqual(cfg["episodes"][0]["stages"], {"index": None})
        with self.assertRaises(ValueError):
            template("trial", {1: 20, 2: 100}, ["apple"])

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
