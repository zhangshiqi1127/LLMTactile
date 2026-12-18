"""Independent recovery, rejection and split tests for the offline estimator."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .calibration_demo import generate
from .material_evidence import closure_study, strain_budget
from .material_trials import (
    AXIAL,
    SLIDE,
    analyze_trials,
    axial_test,
    friction_test,
    samples,
    validate,
)
from .records import read, write


class TrialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        cls.truth = generate(cls.base)
        cls.path = cls.base / "trials.json"

    def test_fem_and_two_distinct_interfaces(self):
        r = analyze_trials(self.path, "synthetic_bench")
        for group in r["sets"]:
            for k, target in self.truth[group["mode"]].items():
                p = group["params"][k]
                self.assertTrue(p["repeatable"])
                self.assertAlmostEqual(p["candidate"] / target, 1, delta=0.005)
                self.assertEqual((p["fit"], p["check"]), (3, 2))

    def test_no_relative_motion_gives_only_demand(self):
        x = samples(self.base / "support-1.csv", SLIDE)
        x[:, 3] = 0
        p = friction_test(x, 0.004, 0.002, 0.01)
        self.assertEqual(p["values"], {})
        self.assertIn("stick_ratio_max", p)

    def test_no_stick_phase_no_static_mu(self):
        x = samples(self.base / "support-1.csv", SLIDE)[60:]
        self.assertNotIn("mu_s", friction_test(x, 0.004, 0.002, 0.01)["values"])

    def test_deflection_or_uncertain_normal_cannot_pass(self):
        x = samples(self.base / "finger-1.csv", SLIDE)
        self.assertFalse(friction_test(x, 0.004, 0.002, 0.45)["values"])
        x[:, 3] *= -1
        self.assertFalse(friction_test(x, 0.004, 0.002, 0.01)["values"])

    def test_below_resolution_or_nonmonotone(self):
        x = samples(self.base / "uniaxial-1.csv", AXIAL)
        p = axial_test(x, 0.004, 0.02, 400.0, 1)
        self.assertNotIn("nu", p["values"])
        x[70, 1] = 0
        self.assertFalse(axial_test(x, 0.004, 0.002, 400.0, 1)["values"])

    def test_rigid_cannot_take_E(self):
        with self.assertRaises(ValueError):
            analyze_trials(self.path, "synthetic_bench", True)

    def test_check_never_changes_the_fit(self):
        trials = [
            {"split": "fit" if i < 3 else "check", "values": {"mu_s": v}}
            for i, v in enumerate([0.59, 0.6, 0.61, 0.6, 1.1])
        ]
        r = validate(trials, "mu_s", True)
        self.assertEqual(r["candidate"], 0.6)
        self.assertFalse(r["repeatable"])
        trials[-1]["values"]["mu_s"] = 0.6
        self.assertFalse(validate(trials, "mu_s", False)["repeatable"])

    def test_duplicate_trace_under_new_name(self):
        cfg = read(self.path)
        row = cfg["sets"][0]["trials"][-1]
        row["file"] = "reused.csv"
        z = samples(self.base / "finger-1.csv", SLIDE)
        z[:, 0] += 1
        np.savetxt(
            self.base / row["file"],
            z,
            delimiter=",",
            header=",".join(SLIDE),
            comments="",
        )
        write(self.base / "bad.json", cfg)
        with self.assertRaisesRegex(ValueError, "重复"):
            analyze_trials(self.base / "bad.json", "synthetic_bench")

    def test_no_transverse_sensitivity(self):
        m = {"closure": [1.0, 2.0], "transverse": [0.001, 0.002]}
        r = strain_budget(
            {
                "gap": [10, 9],
                "noise": 0.01,
                "response": [m, m],
                "id": "r",
                "part": "fit",
                "group": ["g"],
                "strain": 0.03,
            }
        )
        self.assertEqual(r["ratio"], 0.0)

    def test_no_check_offset_fitting_or_e_selection(self):
        m = {"closure": [1.0]}
        rows = [
            {
                "group": [k],
                "part": k,
                "gap": [10, 9, 8],
                "force": [[1, 1], [2, 2], [3, 3]],
                "response": [m, m],
            }
            for k in ("fit", "check")
        ]

        def solve():
            return closure_study(
                rows, [0.3], 0.3, 2e5, 2e5, {"pad": 0.0, "pad_span": [0.0, 0.0]}
            )

        result = solve()
        self.assertAlmostEqual(result["E_Pa"]["robust"], 100000)
        rows[-1]["gap"] = [10, 7, 5]
        self.assertEqual(solve()["E_Pa"], result["E_Pa"])
        self.assertAlmostEqual(solve()["check_mae_mm"]["robust"], 2.5)

    def test_disabled_template_is_idempotent(self):
        from .material_trials import template

        with TemporaryDirectory() as path:
            folder = Path(path)
            write(folder / "object.json", {"name": folder.name, "body_type": "rigid"})
            new = template(folder)
            self.assertEqual(
                [s["mode"] for s in read(new)["sets"]], ["finger", "support"]
            )
            self.assertFalse(new.with_name("trials.json").exists())
            new.write_text("user-edit")
            self.assertEqual(template(folder).read_text(), "user-edit")
