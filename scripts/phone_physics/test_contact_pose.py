"""Pose and contact invariants that must hold without any real episode data."""

import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .contact_fit import config
from .contact_pose import biases, heights, outline, residuals, signed
from .kernel import fast, wrench
from .pose_check import verify
from .test_contact import BODY, PAD, fixture


def oriented():
    c = fixture()
    c.pose = {
        "xyz_m": [0.0, 0.0, 0.23],
        "support_mm": 30.0,
        "axes_m": [0.03, 0.02, 0.03],
        "wxyz": [1.0, 0.0, 0.0, 0.0],
        "skin_m": 0.0,
    }
    return c


class OrientedContact(unittest.TestCase):
    def test_rotation_controls_contacts(self):
        c = oriented()
        cfg = config(c, BODY, 0.6, 4e5, PAD)
        q = 2**-0.5
        yaw = np.array([[q, 0.0, 0.0, q]])
        state = np.zeros((1, 9))
        state[0, 2] = 0.23
        a = c.paths["measured"][:1]

        def forces(rot):
            return wrench(
                0.001, np.array([cfg]), state, np.zeros((1, 3, 6)), a, a, rotation=rot
            )[0, 6:]

        self.assertGreater(forces(np.array([[1.0, 0, 0, 0]])).min(), 0)
        np.testing.assert_array_equal(forces(yaw), [0, 0])
        c.pose["wxyz"] = yaw[0].tolist()
        tr = fast(c.time, c.paths["measured"], config(c, BODY, 0.6, 4e5, PAD))
        np.testing.assert_array_equal(tr[:, 3:5], 0)
        with self.assertRaises(ValueError):
            forces(None)

    def test_body_frame_invariance(self):
        r = Rotation.from_rotvec([0.1, 0.24, 1.4]).as_matrix()
        pts = np.array([[1.5, 0.1, 0.2], [0.3, 0.4, 0.7]])
        a = np.array([2.0, 1.2, 1.6])
        np.testing.assert_allclose(
            signed(pts, np.eye(3), a, 0), signed(pts @ r.T + 2, r, a, 2)
        )

    def test_support_and_native_pose(self):
        xyz = np.array([[30, 0, 0], [-30, 0, 0], [0, 0, -18]], float)
        R = Rotation.from_euler("y", 90, degrees=True)
        self.assertAlmostEqual(heights(xyz, R.as_matrix()[None])[0], 30.0)
        c = oriented()
        c.pose["wxyz"] = np.roll(R.as_quat(), 1).tolist()
        cfg = config(c, BODY, 0.6, 4e5, PAD, shift=(3, 0))
        native = {
            "rotation_wxyz": [(-np.array(c.pose["wxyz"])).tolist()],
            "xy_mm": [[0, 0]],
            "z_mm": [0],
        }
        t = {"clip": 0, "shift": [3, 0], "config": cfg, "native": native}
        o = {"clips": [{"pose": c.pose}], "trials": [t]}
        verify(o, xyz)
        native["rotation_wxyz"] = [[1, 0, 0, 0]]
        with self.assertRaises(ValueError):
            verify(o, xyz)

    def test_feedback_is_causal_and_no_contact_means_no_load(self):
        c = oriented()
        cfg = config(c, BODY, 0.6, 4e5, PAD)
        a = c.paths["measured"]
        u = np.full(len(a), 3.0)
        x = fast(c.time, a, cfg, u)
        c.response = (0.6, 0.15)
        q = config(c, BODY, 0.6, 4e5, PAD)
        y = fast(c.time, a, q, u)
        self.assertGreater(abs(y[:, 7:]).max(), 0)
        self.assertFalse(np.allclose(x[:, 3:5], y[:, 3:5]))
        u[12:] = 1.0
        np.testing.assert_allclose(y[:12], fast(c.time, a, q, u)[:12])
        np.testing.assert_array_equal(fast(c.time, a + 1, q, u)[:, 3:], 0)

    def test_sliding_limit(self):
        c = oriented()
        a = c.paths["measured"][:1].copy()
        a[0, 1] = 0.7
        b = a.copy()
        b[..., 1] += 0.003
        state = np.zeros((1, 9))
        state[0, 2] = 0.23
        readings = []
        for drop in (0, 0.3):
            c.response = (0.0, drop)
            extra = np.zeros((1, 3, 2))
            f = wrench(
                0.001,
                np.array([config(c, BODY, 0.5, 4e5, PAD)]),
                state,
                np.zeros((1, 3, 6)),
                a,
                b,
                rotation=np.array([c.pose["wxyz"]]),
                extra=extra,
            )[0]
            self.assertGreater(extra[0, 0, 1], 0)
            self.assertEqual(extra[0, 1, 1], 0)
            readings.append(abs(f[1] / f[6]))
        np.testing.assert_allclose(readings, [0.5, 0.35], atol=1e-5)

    def test_camera_bias_excludes_validation_and_check(self):
        clip = SimpleNamespace(
            meta={"part": "fit"},
            images={
                k: {"center": np.array([2.0, 4]), "uv": np.array([1.0, 3.0])}
                for k in ("front", "left")
            },
        )
        held = SimpleNamespace(meta={"part": "check"})
        jobs = [
            (None, {"split": "fit"}, [clip, held], None),
            (None, {"split": "validation"}, [None], None),
        ]
        self.assertEqual(biases(jobs), {"front": [1.0, 1.0], "left": [1.0, 1.0]})

    def test_asymmetric_silhouette(self):
        pts = np.random.default_rng(432).normal(size=(300, 3))
        pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * [38, 19, 20]

        def hull(yaw):
            return outline(
                pts,
                Rotation.from_euler("z", yaw, degrees=True).as_matrix(),
                [-0.41, -0.15, 0.22],
                [0, 0],
                "front",
            )

        mask = np.zeros((480, 640), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(hull(90)).astype("int32"), 255)
        obs = {"mask": mask, "width": np.ones(16) * 33}
        self.assertEqual(residuals(hull(90), obs)["iou"], 1)
        self.assertLess(residuals(hull(0), obs)["iou"], 0.8)
