"""Run from the repository root using python -m unittest scripts.phone_physics.test_pipeline."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import assets
from .actions import analyze, partition, reviewed_contacts
from .assets import initial, simulator
from .compliance import contraction, fit_probes
from .fit import calibrated, infer
from .records import Episode, assignments, scan, write
from .signals import G, summarize


class Tests(unittest.TestCase):
    def test_scan_and_preserve(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, n in [("a", 2), ("b", 6)]:
                ds = root / name
                write(
                    ds / "meta/info.json",
                    {
                        "chunks_size": 3,
                        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                    },
                )
                with (ds / "meta/episodes.jsonl").open("w") as f:
                    for i in range(n + 1):
                        print(f'{{"episode_index": {i}, "length": 2}}', file=f)
                        if i == n:
                            continue
                        path = ds / f"data/chunk-{i // 3:03}/episode_{i:06}.parquet"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        pq.write_table(pa.table({"episode_index": [i, i]}), path)
            m, c = scan(root)
            self.assertEqual([len(m[x]) for x in ["a", "b"]], [2, 6])
            path = root / "episodes.json"
            m["b"][4].update(name="ball", split="validation", notes="留用")
            write(path, {"datasets": m})
            m, c = scan(root)
            self.assertEqual(m["b"][4]["notes"], "留用")
            self.assertEqual(assignments(m, c, "ball", "validation")[0][1], 5)
            with self.assertRaises(ValueError):
                assignments(m, c, "ball", "fit")
            m["a"].append(m["a"][0])
            write(path, {"datasets": m})
            with self.assertRaises(ValueError):
                scan(root)

    def synthetic(self):
        t = np.arange(600) / 20
        z = np.zeros(len(t))
        f = np.zeros((len(t), 3))
        f[:, 2] = 0.7
        touch = np.zeros((len(t), 5, 3))
        for i in (80, 220, 360, 490):
            touch[i : i + 75, :2, 2] = 4
            z[i + 10 : i + 65] = 0.02
            f[i + 10 : i + 65, 2] -= 0.135 * G
        return Episode(
            "test",
            1,
            t,
            z,
            f,
            touch,
            np.tile(np.eye(3), (len(t), 1, 1)),
            np.zeros((len(t), 6)),
            np.zeros((len(t), 5), bool),
            None,
        )

    def process(self, ep, windows=()):
        s = summarize(ep)
        analyze(ep, s)
        partition([s])
        reviewed_contacts(ep, s, windows)
        return s

    def test_measured_mass_and_holdout(self):
        e = self.synthetic()
        s = self.process(e)
        p = {"model": "rigid", "source": "fixture", "mass_kg": 0.2, "friction": 0.55}
        g = {"volume_m3": 0.00012}
        before = infer([s], p, None, g, {}, "contact_bout")
        self.assertIsNone(before["estimated"]["mass_kg"])
        self.assertIsNone(before["estimated"]["density_kg_m3"])
        self.assertIsNone(before["genesis"])
        s["events"][-1]["load_N"] += 4
        after = infer([s], p, 0.123, g, {}, "contact_bout")
        self.assertAlmostEqual(after["estimated"]["mass_kg"], 0.123)
        self.assertAlmostEqual(after["estimated"]["density_kg_m3"], 1025.0)
        self.assertNotIn("E_Pa", after["estimated"])
        self.assertNotIn("nu", after["estimated"])
        self.assertNotIn("fem_material", after["genesis"])
        self.assertEqual(after["diagnostics"]["counts"]["check"]["grasp"], 1)
        self.assertEqual(partition([s, self.process(e)]), "last_episode")
        self.assertTrue(all(a["partition"] == "fit" for a in s["actions"]))

    def test_authoritative_object(self):
        geo = {"volume_m3": 0.00012, "dimensions_mm": [50, 60, 58], "sphericity": 0.97}
        with tempfile.TemporaryDirectory() as d, patch.object(assets, "INBOX", Path(d)):
            path = Path(d) / "test" / "object.json"
            write(
                path.parent / "physics_prior.json",
                {"mass_kg": 0.1, "model": "fem", "E_Pa": 400000, "nu": 0.38},
            )
            for body in ["rigid", "soft", None]:
                write(path, {"body_type": body, "mass_g": None})
                p, m = initial("test", geo)
                self.assertIsNone(m)
                self.assertNotIn("mass_kg", p)
                self.assertEqual("nu" in p, body == "soft")
                self.assertEqual("E_Pa" in p, body == "soft")
            write(path, {"mass_g": 125, "body_type": "rigid"})
            p, m = initial("test", geo)
            self.assertAlmostEqual(m, 0.125)
            for bad in ({"mass_g": True}, {"mass_g": -1}, {"body_type": "foo"}):
                write(path, bad)
                with self.assertRaises(ValueError):
                    initial("test", geo)
            write(path, {"body_type": None, "mass_g": 125})
            p, m = initial("test", geo)
            self.assertIsNone(
                infer([self.process(self.synthetic())], p, m, geo, {}, "contact_bout")[
                    "genesis"
                ]
            )

    def test_without_lift(self):
        ep = self.synthetic()
        ep.z[:] = 0
        s = self.process(ep)
        self.assertFalse(s["events"])
        self.assertEqual(len([a for a in s["actions"] if a["kind"] == "grasp"]), 4)
        self.assertTrue(all(a["kind"] != "slip" for a in s["actions"]))
        ep = self.synthetic()
        ep.saturated[:, 0] = True
        self.assertFalse(summarize(ep)["events"])
        ep.touch[:] = 0
        self.assertFalse(self.process(ep)["actions"])

    def test_single_finger_press_and_slide(self):
        e = self.synthetic()
        e.touch[:] = 0
        e.z[:] = 0
        e.xy = np.zeros((len(e.t), 2))
        e.wrench[:] = 0
        x = np.r_[np.linspace(0, 5, 20), np.linspace(5, 0, 20)]
        sl = slice(20, 60)
        e.z[sl] = -x / 1000
        e.wrench[sl, 2] = 2 * x
        e.touch[sl, 1, 2] = 2 * x
        s = self.process(e)
        press = next(a for a in s["actions"] if a["kind"] == "press")
        self.assertAlmostEqual(press["stiffness_N_mm"], 2)
        self.assertFalse(s["events"])
        self.assertFalse(any(a["kind"] == "slide" for a in s["actions"]))
        e.xy[sl, 0] = np.linspace(0, 0.05, len(x))
        e.touch[sl, 1, 0] = x
        s = self.process(e)
        self.assertTrue(any(a["kind"] == "slide" for a in s["actions"]))
        self.assertFalse(any("stiffness_N_mm" in a for a in s["actions"]))
        e.xy[:] = 0
        e.saturated[30, 1] = True
        self.assertFalse(any("stiffness_N_mm" in a for a in self.process(e)["actions"]))

    def test_contact_review(self):
        e = self.synthetic()
        e.touch[:, 0, 0] = e.touch[:, 0, 2] * 0.6
        e.touch[:, 1, 0] = e.touch[:, 1, 2] * 0.35

        def window(k, finger, kind):
            return {
                "kind": kind,
                "frames": [k, k + 3],
                "finger": finger,
                "normal_sensor": [0, 0, 1],
                "bias_N": [0, 0, 0],
            }

        windows = [
            w
            for i in (90, 230, 370, 500)
            for w in [window(i, "thumb", "slip_onset"), window(i + 5, "index", "slide")]
        ]
        e.touch[490:565, :, 0] *= 2
        s = self.process(e, windows)
        p = {"model": "rigid", "source": "fixture", "friction": 0.72}
        out = infer([s], p, None, {"volume_m3": 0.001}, {}, "contact_bout")
        self.assertAlmostEqual(out["estimated"]["friction"], 0.6)
        self.assertAlmostEqual(out["estimated"]["sliding_friction"], 0.35)
        self.assertEqual(out["diagnostics"]["friction"]["slide"]["check_bouts"], 1)
        with self.assertRaises(ValueError):
            self.process(e, windows + windows)
        e.saturated[90, 0] = True
        with self.assertRaises(ValueError):
            self.process(e, windows)

    def test_shear_and_pressure_shift(self):
        e = self.synthetic()
        e.pressure = np.zeros((len(e.t), 5, 120))
        e.pressure[80:112, 0, 0] = 1
        e.pressure[112:150, 0, -1] = 1
        e.touch[80:112, 0, 0] = 2
        s = self.process(e)
        slips = [x for x in s["actions"] if x["kind"] == "slip"]
        self.assertEqual(len(slips), 1)
        self.assertLess(abs(slips[0]["peak_frame"] - 112), 4)
        self.assertFalse(s["reviewed"])

    def test_compression(self):
        probes = []
        for offset in [55, 60, 70]:
            f = np.column_stack([np.linspace(0.5, 5, 14)] * 2)
            r = [0.01, 0.011]
            gap = offset - contraction(f, r, 0.39, 4.2e5)
            probes.append(
                {"probe": {"sensor_z_N": f, "effective_radius_m": r, "gap_mm": gap}}
            )
        report = fit_probes(probes, [], 0.39, 1e6)
        self.assertTrue(report["accepted"])
        self.assertAlmostEqual(report["candidate_Pa"] / 4.2e5, 1, places=5)
        self.assertFalse(fit_probes(probes[:1], [], 0.39, 1e6)["accepted"])
        same = [x | {"group": ["ds", 1, 1]} for x in probes]
        self.assertFalse(fit_probes(same, [], 0.39, None)["accepted"])

    def test_weak_and_review(self):
        from .records import apply_review

        ep = self.synthetic()
        ep.touch *= 0.05
        ep.pressure = np.zeros((600, 5, 120))
        self.assertFalse(self.process(ep)["actions"])
        ep.pressure[80:155, :2, 0] = 4
        self.assertEqual(self.process(ep)["weak_contact_frames"], 75)
        rule = {"sha256": "version", "end_exclusive": 120, "exclude_fingers": [0]}
        with self.assertRaises(ValueError):
            apply_review(ep, rule, "other")
        apply_review(ep, rule, "version")
        self.assertEqual(len(ep.pressure), 120)
        self.assertFalse(ep.touch[:, 0].any())
        self.assertFalse(any(a["kind"] == "grasp" for a in self.process(ep)["actions"]))

    def test_static_patch(self):
        from .elastic import stiffness

        # Affine uniaxial strain with free lateral contraction, E=1, unit strain.
        x = np.array([[0.0, 0, 0], [2.0, 0.1, 0.4], [0.0, 1.0, 0.6], [0.1, 0.2, 1.0]])
        nu = 0.35
        K, vol = stiffness(x, np.array([[0, 1, 2, 3]]), nu)
        u = (x * np.array([1, -nu, -nu])).ravel()
        self.assertAlmostEqual(u @ (K @ u), vol)
        np.testing.assert_allclose(K @ np.ones(12), 0, atol=1e-12)
        np.testing.assert_allclose(
            K @ np.cross(x, [0.5, 0.2, -1]).ravel(), 0, atol=1e-12
        )

    def test_regularization_and_split(self):
        def ramp(k):
            force = np.linspace(0.4, 3, 14)
            return {
                "probe": {
                    "gap_mm": 40 - force * k,
                    "sensor_z_N": np.c_[force, force],
                    "mesh_mm_per_N": 0.6,
                }
            }

        cases = [ramp(1), ramp(1)]
        a = fit_probes(cases, [ramp(12)], 0.35, 1e5)
        b = fit_probes(cases, [ramp(1)], 0.35, 1e5)
        self.assertTrue(a["accepted"])
        self.assertAlmostEqual(a["candidate_Pa"], 60000, places=3)
        self.assertEqual(a["candidate_Pa"], b["candidate_Pa"])
        self.assertGreater(a["check_gap_mae_mm"][1], b["check_gap_mae_mm"][1])
        bad = fit_probes([ramp(0.55), ramp(0.8)], [], 0.35, 1e5)
        self.assertFalse(bad["accepted"])
        self.assertGreater(
            bad["leave_one_bout_gap_mae_mm"], bad["leave_one_bout_prior_mm"]
        )

    def test_slide_sign(self):
        from .actions import slide_proxy

        e = self.synthetic()
        e.xy = np.c_[e.t * 0.02, e.t * 0]
        e.joints = np.zeros((600, 12))
        f = np.tile([-1.0, 0.2, 2], (600, 1))

        def score():
            return slide_proxy(e, slice(0, 15), f, np.ones(15, bool), 1, True)

        self.assertAlmostEqual(score()["apparent_ratio"], 0.5)
        f[:, 0] *= -1
        self.assertNotIn("apparent_ratio", score())

    def test_shell_gravity(self):
        from .native import check_gravity

        v = {"model": "fem", "friction": 0.45, "mass_kg": 0.002, "E_Pa": 2e7, "nu": 0.3}
        options = simulator(v, 5e-6, True)
        self.assertEqual(options["fem_material"]["E"], v["E_Pa"])
        dt = options["sim_options"]["dt"]
        dz = -6 * 9.81 * dt**2
        ideal = np.tile([0.0, 0.0, dz], (10, 1))
        check_gravity(dt, dz, ideal)
        with self.assertRaises(ValueError):
            check_gravity(dt, dz, ideal * 0.004)
        with self.assertRaises(ValueError):
            check_gravity(dt, dz * 0.2)
        ideal[:5, 0] = dz
        ideal[5:, 0] = -dz
        with self.assertRaises(ValueError):
            check_gravity(dt, dz, ideal)

    def test_calibrations_and_genesis(self):
        p = {"model": "fem", "friction": 0.4, "nu": 0.43, "mass_kg": 0.1, "E_Pa": 1e5}
        result = calibrated(
            p,
            {
                "slip_onset_N": [[5, 3], [10, 6]],
                "uniaxial_strain": [[-0.01, 0.003], [-0.02, 0.006]],
            },
        )
        self.assertAlmostEqual(result["friction"], 0.6)
        self.assertAlmostEqual(result["nu"], 0.3)
        cfg = simulator(p | result, 0.0001)
        self.assertAlmostEqual(
            np.sqrt(cfg["hand_coup_friction"] * cfg["fem_material"]["friction_mu"]), 0.6
        )
        self.assertNotIn("cube_density", cfg["environment_kwargs"])
        with self.assertRaises(ValueError):
            calibrated(p, {"uniaxial_strain": [[1, 1], [1, 1]]})


if __name__ == "__main__":
    unittest.main()
