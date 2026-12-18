#!/usr/bin/env python3
"""Log the independent FEM pilot's contact estimator inputs without changing it."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
import verify_48_soft_contact_pilot  # install only in this process
from risk_mvp import soft_grasp

argv = sys.argv[1:]
out = Path(argv[argv.index('--out')+1])
if out.exists() and any(out.iterdir()):
    raise FileExistsError(out)
original = soft_grasp.SoftScene.finger_contacts
records = []

def instrumented(self, tau, vimp, J=None):
    result = original(self, tau, vimp, J)
    row = {key: np.stack([result[f][key] for f in soft_grasp.FINGERS], axis=1)
           for key in ('fn_imp', 'fn_servo', 'pairs', 'g', 'has')}
    row['normal_concentration'] = np.linalg.norm(self.pair_nrm,axis=2)/np.maximum(self.pair_n,1)
    row['tau_impulse'] = np.stack([tau[:, self.cols[f]] for f in soft_grasp.FINGERS], axis=1)
    torque = soft_grasp.to_np(self.robot.get_dofs_control_force(self.idx)).reshape(self.N,18)
    row['tau_servo'] = np.stack([torque[:, self.cols[f]] for f in soft_grasp.FINGERS], axis=1)
    lead = self.target-self.q()
    row['target_minus_q'] = np.stack([lead[:, self.cols[f]] for f in soft_grasp.FINGERS], axis=1)
    records.append(row)
    return result

soft_grasp.SoftScene.finger_contacts = instrumented
try:
    soft_grasp.main()
finally:
    out.mkdir(parents=True, exist_ok=True)
    if records:
        np.savez_compressed(out/'force_estimator_diagnostics.npz',
                            **{k: np.stack([r[k] for r in records]) for k in records[0]})
