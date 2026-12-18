"""Synthetic invariants for the observation model, independent of user captures."""

from types import SimpleNamespace
import unittest
import numpy as np
from .joint_sensors import patch_delta, windows
from .joint_vision import flow, fuse, jacobian, classify, time_test
from .joint_fit import friction, elasticity
from .joint import summarize
from .joint_fem import response


def event(kind, ratio, g=0, part="fit"):
    return dict(
        kind=kind,
        normal_N=2.0,
        shear_N=2.0 * ratio,
        group=["ds", 1, g],
        array=True,
        zero_frames=10,
        status="paired",
        part=part,
    )


class ContactTests(unittest.TestCase):
    def test_array_sees_shear_redistribution_even_with_fixed_sum(self):
        a = np.zeros((6, 120, 3))
        a[:, :4, 2] = 5
        a[:3, 1, 0] = a[3:, 0, 0] = 2
        tv, d = patch_delta(a, 3)
        self.assertEqual(tv, 0)
        self.assertGreater(d, 1)
        a[3:] = a[:3]
        self.assertEqual(patch_delta(a, 3), (0, 0))

    def test_peak_requires_continuous_valid_load(self):
        raw = np.zeros((12, 5, 120, 3))
        raw[4:10, 0, :4, 2] = 2
        raw[4:7, 0, 0, 0] = 4
        raw[7:10, 0, 3, 0] = 4
        touch = np.zeros((12, 5, 3))
        touch[4:10, 0, 2] = 1
        touch[4:7, 0, 0] = 0.9
        touch[7:10, 0, 0] = 0.3
        e = SimpleNamespace(
            t=np.arange(12) / 15,
            dataset="d",
            episode=1,
            touch=touch,
            pressure=raw[..., 2],
            saturated=np.zeros((12, 5), bool),
        )
        ct = np.zeros_like(touch)
        ct[7:, 0, 0] = 1
        s = SimpleNamespace(
            ep=e, summary=dict(actions=[dict(bout=0, partition="check")], rate_hz=15)
        )
        tip = (np.tile(np.eye(3), (12, 1, 1)), np.zeros((12, 3)))
        scan = lambda: list(windows(s, raw, ct, [tip], [np.tile([0, 0, 1], (120, 1))]))
        rows = scan()
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["array"])
        self.assertEqual(rows[0]["part"], "check")
        e.saturated[6, 0] = True
        self.assertEqual(scan(), [])
        e.saturated[:] = False
        touch[7:, 0, 2] = 0.2
        self.assertEqual(scan(), [])

    def test_relative_motion(self):
        pts = np.array([0.0, 3.0, 7.0])[:, None, None] * np.ones((3, 9, 2))
        frames = [0, 2, 5]
        attached = flow("slide", pts, pts[:, 0], frames)
        self.assertTrue(attached["object_only"])
        self.assertFalse(attached["pass_motion"])
        self.assertTrue(flow("slide", pts, np.zeros((3, 2)), frames)["pass_motion"])
        self.assertFalse(classify("slide", np.array([[4, 0], [-4, 0]]), frames))
        self.assertTrue(classify("onset", np.array([[0, 0], [4, 0]]), frames))
        self.assertFalse(classify("onset", np.array([[3, 0], [4, 0]]), frames))

    def test_normal_motion_veto_and_timing(self):
        world = np.tile([0.3, 0.1, 0.24], (3, 1))
        d = np.array([[4.0, 0, 0], [5.0, 0, 0]])
        views = {}
        for cam in ("front", "left"):
            px = d @ jacobian(world[0], cam)
            views[cam] = dict(pass_motion=True, relative_px=px, object_px=px)
        ev = dict(
            kind="slide",
            array=True,
            track=world,
            frames=[0, 2, 5],
            views=views,
            normal_world=[1, 0, 0],
        )
        self.assertEqual(fuse(ev), "compression")
        ev["normal_world"] = [0, 1, 0]
        self.assertEqual(fuse(ev), "paired")
        self.assertEqual(
            time_test(
                ev, [world, world + np.array([[0, 0, 0], [0.004, 0, 0], [0.009, 0, 0]])]
            )[1],
            "motion",
        )
        ev["views"] = {}
        self.assertEqual(fuse(ev), "unseen")

    def test_holdout_independence_and_missing_mode(self):
        a = event("slide", 0.64)
        b = event("slide", 1, 1, "check")
        out = friction([a] * 20 + [b], 0.5)
        self.assertEqual(out["slide"]["train"], 1)
        self.assertEqual(out["slide"]["confidence"], "low")
        self.assertNotIn("value", out["onset"])
        self.assertAlmostEqual(out["slide"]["value"], 0.64)
        b["shear_N"] = 9
        self.assertEqual(out["slide"]["value"], friction([a, b], 0.5)["slide"]["value"])
        self.assertEqual(summarize([a] * 20 + [b])["slide"]["groups"], 2)
        a["status"] = "unseen"
        self.assertNotIn("value", friction([a, b], 0.5)["slide"])

    def test_joint_constraint(self):
        rows = [event("onset", 0.5), event("slide", 0.8)]
        f = friction(rows, 0.6)
        self.assertGreaterEqual(f["onset"]["value"], f["slide"]["value"])
        self.assertLess(f["onset"]["unconstrained"], f["slide"]["unconstrained"])

    def test_axial_alone_cannot_assign_nu(self):
        g = [0.2, 0.3, 0.4]
        model = dict(span_mm=50, closure=[0.8] * 3, transverse=[0.01, 0.02, 0.03])
        e = dict(
            kind="squeeze",
            part="fit",
            gap=[50, 49.2, 48.4],
            force=[[1, 1], [2, 2], [3, 3]],
            group=["ds", 1, 3],
            response=[model, model],
            noise=0.005,
        )
        solve = lambda: elasticity(
            [e], g, dict(E_Pa=1e5, nu=0.4), dict(pad=0, pad_span=[0, 0])
        )
        self.assertIsNone(solve()["nu"])
        e["strain"] = 0.04
        fit = solve()
        self.assertAlmostEqual(fit["nu"], 0.3)
        self.assertAlmostEqual(fit["E_Pa"], 1e5)
        self.assertEqual(fit["confidence_nu"], "low")

    def test_mesh_response(self):
        import trimesh

        rows = [dict(sigma_mm=[4, 5], gap=[58.0])]
        response(
            trimesh.creation.icosphere(subdivisions=2, radius=0.03), rows, [0.2, 0.4]
        )
        for r in rows[0]["response"]:
            self.assertTrue(np.all(np.array(r["closure"]) > 0))
            self.assertGreater(r["transverse"][1], r["transverse"][0])
