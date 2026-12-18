"""Behavior protocol tests without recordings, GPU or Genesis."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .behavior_data import ledger
from .behavior_model import Command, Target, command, measure, simulate
from .behavior_search import SCALE, by_group, decision, search
from .behavior_step import choose_step
from .contact_fit import combined, config
from .kernel import fast
from .test_contact import BODY, PAD
from .test_contact_pose import oriented


class Behavior(unittest.TestCase):
    def test_whole_group_veto_in_both_directions(self):
        a, b = ["ep", 1, 0], ["ep", 1, 1]
        p = dict(
            episodes=[
                dict(
                    actions=[
                        dict(group=a, partition="fit"),
                        dict(group=b, partition="check"),
                    ]
                )
            ]
        )
        clips = [
            dict(group=g, part=k, pair=[0, 1], start=i, skip=None)
            for i, (g, k) in enumerate([(a, "fit"), (a, "check"), (b, "fit")])
        ]
        result = ledger(p, dict(clips=clips))
        self.assertTrue(all(x["part"] == "check" for x in result["groups"] + clips))
        self.assertEqual(p["episodes"][0]["actions"][0]["partition"], "fit")
        clips[0]["group"] = ["unknown", 1, 8]
        with self.assertRaises(ValueError):
            ledger(p, dict(clips=clips))

    def test_search_fails_closed_on_holdout(self):
        c = oriented()
        c.meta["part"] = "check"
        for fn in (search, choose_step):
            with self.assertRaises(ValueError):
                fn([(c, None, None)], {})

    def test_group_weight(self):
        a = dict.fromkeys(SCALE, 2.0)
        b = dict.fromkeys(SCALE, 4.0)
        b["closure_mm"] = None
        result = by_group([((1,), a), ((1,), a), ((2,), b)])
        self.assertEqual(result["height_mm"], 3.0)
        self.assertEqual(result["closure_mm"], 2.0)

    def test_no_single_group_or_regression_promotion(self):
        before = dict.fromkeys(SCALE, 1.0)
        after = dict.fromkeys(SCALE, 0.25)

        def check(n):
            return decision(
                dict(prior=before, robust=after),
                dict(prior=[2] * 5, robust=[1] * 5),
                [],
                2,
                n,
                True,
                True,
            )["recommend"]

        self.assertFalse(check(1))
        self.assertTrue(check(2))
        after["force_N"] = 1.1
        self.assertFalse(check(2))

    def test_modulus_ratio_is_ambiguous(self):
        e = 4e5
        self.assertAlmostEqual(
            combined(PAD, e, 0.3, 0.012, 0.03),
            combined(PAD, e * (1 - 0.45**2) / (1 - 0.3**2), 0.45, 0.012, 0.03),
        )

    def test_same_integrator_including_slip(self):
        c = oriented()
        cfg = config(c, BODY, 0.6, 4e5, PAD)
        limit = np.full(len(c.time), 4.0)
        a = simulate(c.time, c.paths["measured"], cfg, limit)
        b = fast(c.time, c.paths["measured"], cfg, limit)
        np.testing.assert_allclose(
            a[:, [0, 1, 2, 3, 4, 9, 10, 11, 12]], b, rtol=1e-11, atol=1e-12
        )
        np.testing.assert_allclose(np.linalg.norm(a[:, 5:9], axis=1), 1.0)

    def test_no_future_sensor_in_command(self):
        c = oriented()
        c.meta["pair"] = [0, 1]
        c.free = np.zeros((len(c.time), 12))
        c.angles = {k: np.zeros((len(c.time), 18)) for k in ["anchored", "measured"]}
        c.load[:] = 1.0
        settings = dict(
            gain_N_mm=1.0,
            projection=0.5,
            opening=1.0,
            lag_s=0.05,
            release_gain=0.5,
            reserve_N=0.5,
            gain_ratio=1.0,
            recession_mm_N=0.6,
            kinetic_drop=0.15,
        )
        m = dict(pad=PAD, drive=settings)
        prior = dict(BODY, friction=0.6, E_Pa=4e5)
        a = command(c, prior, m)
        c.load[1:] = 42
        c.angles["measured"][1:, 6:] = 0.75
        c.paths["measured"][1:] = 3
        c.observed[1:] = 500
        b = command(c, prior, m)
        np.testing.assert_array_equal(a.cloud, b.cloud)
        np.testing.assert_array_equal(a.limit, b.limit)
        self.assertEqual(a.cfg, b.cfg)
        self.assertAlmostEqual(
            a.settings(dict(mu=0.6, E_Pa=4e5))[3], config(c, BODY, 0.6, 4e5, PAD)[3]
        )

    def test_missing_contact_is_penalized(self):
        c = oriented()
        cfg = config(c, BODY, 0.6, 4e5, PAD)
        t = c.time
        cmd = Command(t, c.paths["measured"], np.ones(len(t)), cfg, 0.0)
        obs = Target(
            c.observed,
            np.ones_like(c.load),
            c.reliable,
            np.ones(c.load.shape + (1,)),
            np.zeros(len(t)),
            np.zeros(len(t), bool),
            cmd.cloud[0] * 1000,
            {},
        )
        y = np.zeros((len(t), 13))
        y[:, 5] = 1.0
        score = measure(cmd, obs, y, cfg)
        self.assertEqual(score["patch"], 1.0)
        self.assertEqual(score["contact_error"], 1.0)
        self.assertIsNone(score["closure_mm"])

    def test_common_step_backoff(self):
        c = oriented()
        cmd = SimpleNamespace(cfg=[0.0] * 6)
        with patch(
            "scripts.phone_physics.behavior_step.profile",
            side_effect=[ArithmeticError(), *([None] * 5)],
        ):
            dt = choose_step([(c, cmd, None)], {})
        self.assertEqual(dt, 0.0005)
        self.assertEqual(dt, cmd.cfg[5])

    def test_interventions_are_fixed(self):
        from .behavior_diagnostics import variants

        a = dict(mu=0.6, E_Pa=3e5)
        b = dict(mu=0.4, E_Pa=2e5)
        r = dict(params=dict(prior=a, robust=b))
        p = dict(prior=dict(nu=0.4), estimated=dict(friction=0.5, E_Pa=1e5, nu=0.4))
        result = variants(r, p)
        self.assertEqual(result["mu_only"], dict(mu=0.4, E_Pa=3e5))
        self.assertEqual(result["E_only"], dict(mu=0.6, E_Pa=2e5))
        self.assertEqual(result["existing"], dict(mu=0.5, E_Pa=1e5))
        p["estimated"]["nu"] = 0.3
        with self.assertRaises(ValueError):
            variants(r, p)
