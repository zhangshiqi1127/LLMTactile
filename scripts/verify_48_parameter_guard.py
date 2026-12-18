#!/usr/bin/env python3
"""Live Genesis integration check: two parameter sets survive two restores."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from dataset48_parameter_guard import install_post_reset_guard
from risk_mvp.scene import GraspScene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    sc = GraspScene('glass_cup', 2, backend=a.backend)
    snap = json.loads((ROOT/'outputs/risk_mvp/snapshots/glass_cup.json').read_text())
    sc.set_mass([.155, .175])
    sc.set_friction([.44, .76])
    def state():
        ratio = sc.obj._solver.get_geoms_friction_ratio([sc.obj.base_link.geom_start])
        return dict(object_mass_kg=np.asarray(sc.obj.get_mass().cpu()).reshape(-1).tolist(),
                    object_friction_ratio=np.asarray(ratio.cpu()).reshape(2,-1)[:,0].tolist())
    before = state()
    sc.restore(snap)
    after = state()
    audit = install_post_reset_guard(sc, [.155, .175], [.44, .76])
    sc.restore(snap)
    sc.set_friction([.8, .8])  # deliberately disturb state before next reset
    sc.set_mass([.09, .09])
    sc.restore(snap)
    assert audit['restore_count'] == 2
    audit['unprotected_reset_probe'] = dict(before=before, after=after)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
