"""Small deterministic tests. The native rig also runs six controls on every invocation."""

import unittest

import numpy as np

from .motion import track
from .replay import (
    GRID,
    assess,
    decision,
    evidence,
    fast,
    prepare,
    shared_model,
    split,
    transfer,
)


def sample():
    t = np.arange(46) / 15
    z = 50 * np.clip(t - 0.2, 0, 1)
    return {
        "t": t,
        "N": t * 0 + 2,
        "z": z,
        "stop": len(t),
        "obs": z,
        "group": ["dev", 1, 0],
        "part": "fit",
        "skip": None,
        "weak_hold": False,
        "saturation_fraction": 0.0,
    }


class ReplayTests(unittest.TestCase):
    def test_balance_threshold_and_release(self):
        clip = sample()
        clip["N"][-8:] = 0
        y = fast(clip, np.array([0.4, 0.6]), 0.1)
        self.assertAlmostEqual(y[0].max(), 0.0)
        # Finite force limits acceleration at the velocity step.
        self.assertTrue(49.0 < y[1].max() < 50.0)
        self.assertAlmostEqual(y[1, -1], 0.0)
        self.assertAlmostEqual(fast(clip, np.array([0.6]), 0.2).max(), 0.0)

    def test_no_slip_plateau(self):
        c = sample()
        trials = fast(c, np.r_[GRID, 0.5], 0.1)
        info = assess([c], [trials], 0.5, "fast")
        self.assertIn("只有下侧约束", info["status"])
        self.assertEqual(info["near_mm1"][-1], 2.0)
        self.assertIsNone(info["check"])

    def test_recover_slipping_synthetic(self):
        c = sample()
        c["N"] = np.linspace(3.5, 0.8, len(c["t"]))
        c["obs"] = fast(c, np.array([0.5]), 0.1)[0]
        info = assess([c], [fast(c, np.r_[GRID, 0.8], 0.1)], 0.8, "fast")
        self.assertEqual(info["trial"], 0.5)
        self.assertAlmostEqual(info["fit"]["trial_mm"], 0)
        self.assertGreater(info["fit"]["base_mm"], 2)

    def test_groups_and_heldout_separation(self):
        a, b, c = sample(), sample(), sample()
        b["group"] = c["group"] = ["dev", 1, 1]
        split([a, b, c])
        self.assertEqual([a["part"], b["part"], c["part"]], ["fit", "check", "check"])
        q = fast(a, np.r_[GRID, 0.4], 0.1)

        def run():
            return assess([a, b, c], [q, q, q], 0.4, "fast")

        before = run()
        b["obs"][:] = 0
        after = run()
        self.assertEqual(before["trial"], after["trial"])
        self.assertEqual(after["check_groups"], 1)
        self.assertNotEqual(before["check"], after["check"])
        b["skip"] = c["skip"] = "occluded"
        self.assertIsNone(run()["check"])

    def test_frozen_values_do_not_use_validation(self):
        c = sample()
        model = assess([c], [fast(c, np.r_[GRID, 0.6], 0.1)], 0.6, "fast")
        train = {"split": "fit", "fast": model}
        val = {"split": "validation", "clips": [c], "fast": model.copy()}
        val["fast"]["fit"] = {"grid_mae_mm": [i * 100.0 for i in range(len(GRID))]}
        m = shared_model([train, val])
        self.assertEqual(m, shared_model([train]))
        transfer(val, m)
        self.assertEqual(val["fast"]["transfer"]["objects"], 1)
        self.assertEqual(len(c["fast"]["transfer"]), len(c["t"]))
        self.assertEqual(shared_model([val]), {})

    def test_camera_abstention(self):
        c = sample()
        t = c["t"]
        d = {
            "z": c["z"],
            "forces": np.ones((len(t), 2)),
            "others": t * 0,
            "sat": t * 0,
            "gap": t * 0 + 50,
            "time": t,
            "a": 70,
            "event": {"group": c["group"], "partition": "fit"},
            "pair": [0, 1],
        }
        im = np.full((80, 80, 3), 130, np.uint8)
        self.assertIsNone(
            track(
                [im] * len(t), np.ones((len(t), 2)) * 40, np.ones((len(t), 2)), d["z"]
            )
        )
        a = {"y": d["z"]}
        for b in [None, {"y": a["y"] + 20}]:
            self.assertTrue(prepare(d, [a, b])["skip"])
        clip = prepare(d, [a, a])
        self.assertIsNone(clip["skip"])
        self.assertAlmostEqual(evidence(clip, 0.1)["hold_ratio"], 0.4903325)
        self.assertIsNone(evidence(clip, 0.1)["descent"])
        self.assertEqual(decision(GRID * 0)["near_mm1"], [0.025, 2.0])
