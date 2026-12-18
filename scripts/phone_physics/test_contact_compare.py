"""Small regression checks for synchronized real / simulated media."""

import unittest

import numpy as np

from .contact_compare import event, last_pair, summarize
from .contact_render import CROP, body_pose, camera
from .motion import project


class TestComparison(unittest.TestCase):
    def test_elapsed_contact(self):
        self.assertIsNone(last_pair([[4, 0], [4, 4], [4, 4], [4, 0]]))
        self.assertEqual(last_pair([[2, 2]] * 3 + [[0, 0], [3, 3]]), 2)
        self.assertEqual(event([None, 9, 11, 12, 13, 14]), 2)
        self.assertIsNone(event([12, 12, None, 12, 12, 12]))

    def test_masked_height(self):
        c = {
            "group": ["demo", 1, 0],
            "start": 5,
            "time": list(range(6)),
            "part": "check",
            "observed": [0, 11, None, 15, 14, 13],
            "loaded": [[1, 2]] * 6,
            "saturation_fraction": 0,
        }
        t = {
            "kind": "joint",
            "shift": [0, 0],
            "mu": 0.3,
            "E_Pa": 100000,
            "native": {
                "z_mm": [0, 11, 80, 12, 14, 12],
                "peak_N": 3,
                "forces": c["loaded"],
                "mae_mm": 0.8,
            },
        }
        out = summarize(c, [t], ["delay", "joint"])
        result = out["modes"]["joint"]
        self.assertIsNone(result["event"])
        self.assertEqual(result["tile"], 2)
        self.assertEqual(result["worst"], 3)
        self.assertEqual(result["peak"], 14)
        self.assertEqual(out["valid"], 5)
        self.assertNotIn("initial_positions", out)
        center = dict(t, kind="governed")
        offset = dict(
            center, shift=[3, 0], native=dict(t["native"], z_mm=[0, 0, 3, 2, 0, 0])
        )
        out = summarize(c, [center, offset], ["governed"])
        self.assertEqual(out["modes"]["governed"]["peak"], 14)
        self.assertEqual(
            out["initial_positions"],
            [
                {"xy_mm": [0, 0], "peak_mm": 14, "lifted": False},
                {"xy_mm": [3, 0], "peak_mm": 2, "lifted": False},
            ],
        )

    def test_optical_projection(self):
        xyz = np.array([[-0.43, -0.14, 0.24], [-0.40, -0.10, 0.29]])
        for cam in ("front", "left"):
            u = project(xyz, cam)[0]
            _, view = camera(cam, u[0])
            projected = np.c_[xyz, np.ones(len(xyz))] @ view.T
            rel = projected[:, :2] / projected[:, 2, None] * CROP / 2
            np.testing.assert_allclose(rel, u - u[0], atol=1.0e-8)

    def test_world_pose(self):
        r = {
            "config": [0.1, 0.03, 0.45, 0, 0, 0, -0.41, -0.12],
            "native": {
                "xy_mm": [[0, 0], [5, 7]],
                "z_mm": [0, 11],
                "rotation_wxyz": [[1, 0, 0, 0], [2**-0.5, 0, 0, 2**-0.5]],
            },
        }
        rot, xyz = body_pose(r)
        np.testing.assert_allclose(xyz[1], [-0.405, -0.113, 0.241])
        np.testing.assert_allclose(rot[0], np.eye(3))
        np.testing.assert_allclose(rot[1] @ [1, 0, 0], [0, 1, 0], atol=1.0e-7)
