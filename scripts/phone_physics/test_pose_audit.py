"""Independent checks for the controlled initial placement experiment."""

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import project
from .pose_audit import CAMS, locate_mm, precontact, settings


class PoseAuditTest(unittest.TestCase):
    def test_stereo_recovers_synthetic_translation_with_known_offsets(self):
        bias = {"front": np.array([1, 20]), "left": np.array([5, 16])}
        point = np.array([-480.0, -150.0, 233.0])
        seed = point + [16, 22, -8]
        uv = {k: project(point[None] * 0.001, k)[0][0] + bias[k] for k in CAMS}
        for z in (None, point[2]):
            recovered, error = locate_mm(uv, bias, seed, z)
            np.testing.assert_allclose(recovered, point, atol=1e-5)
            self.assertLess(error, 1e-5)

    def test_pose_change_only_moves_and_restores_floor_support(self):
        base = list(range(19))
        xyz = np.array([[-2.0, -8.0, 3.0], [3.0, 4.0, -6.0]])
        R = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        q = settings(base, np.array([350.0, -160.0, 225.0]), R, xyz)
        self.assertEqual(len(q), len(base))
        self.assertEqual(base, list(range(19)))
        for i in [*range(6), 8, 9, 10, 16, 17, 18]:
            self.assertEqual(q[i], base[i])
        self.assertAlmostEqual(q[15], 0.008)
        np.testing.assert_allclose(q[6:8], [0.35, -0.16])
        np.testing.assert_allclose(
            Rotation.from_quat(np.roll(q[11:15], -1)).as_matrix(), R, atol=1e-9
        )

    def test_already_loaded_history_is_not_table_evidence(self):
        rec = SimpleNamespace(ep=SimpleNamespace(touch=np.ones((50, 2, 3))))
        c = SimpleNamespace(meta={"start": 33})
        with self.assertRaisesRegex(ValueError, "低载荷"):
            precontact(rec, c, None, None)
