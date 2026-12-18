#!/usr/bin/env python3
"""Fixed-geometry force-scale probe for new-parameter legacy failures.

No model/training configuration is changed. The six environments share the
old snapshot and new mass/friction, and differ only in an equal allocator's
force scale. Offline virtual damage is illustrative, not measured damage.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.dataset48_parameter_guard import install_post_reset_guard
from scripts.verify_48_legacy_replay import judgment
from risk_mvp.appearance import canonical_partition
from risk_mvp.episode import TrialConfig, run_trial
from risk_mvp.scene import GraspScene


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--id', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--backend', default='gpu')
    a=ap.parse_args()
    dest=a.out/f'{a.id}.json'
    if dest.exists(): raise FileExistsError(dest)
    prior=json.loads((ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/replay'/f'{a.id}.json').read_text())
    obj=next(x for x in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects'] if x['id']==a.id)
    old=prior['historical_record'];mass=obj['mass_g']['value']/1000;mu=obj['friction_mu']['value']
    scales=np.array([.75,1.,1.25,1.5,1.75,2.])*old['scale']
    mu_hat=min(.5, .8*mu)
    snapdir=ROOT/'outputs/risk_mvp/snapshots'
    snap=json.loads((snapdir/f'{a.id}.json').read_text());part,_=canonical_partition(a.id,snapdir)
    sc=GraspScene(a.id,len(scales),backend=a.backend)
    audit=install_post_reset_guard(sc,np.full(len(scales),mass),np.full(len(scales),mu))
    cfg=TrialConfig(mu_hat=mu_hat,safety=2.,min_safety=1.)
    r=run_trial(sc,snap,part,['equal']*len(scales),np.full((len(scales),part.k),1e6),cfg,
                mass_kg=np.full(len(scales),mass),scale=scales)
    phase=np.asarray(r.log['phase']); lo,hi=obj['damage']['scenario_force_N'];rows=[]
    for i,scale in enumerate(scales):
        forces=r.log['region_F'][:,i,:]
        rows.append(dict(scale=float(scale),scale_relative_to_archived=float(scale/old['scale']),
            held=bool(not r.dropped[i]),lifted_mm=1000*float(r.log['lifted_m'][i]),
            max_region_force_N=float(forces.max()),
            max_target_per_finger_N=float(r.log['target'][:,i,:].max()),
            allocation_feasible_fraction=float(r.log['alloc_ok'][:,i].mean()),
            low=judgment(forces,phase,[lo]*part.k),mid=judgment(forces,phase,[(lo+hi)/2]*part.k),
            high=judgment(forces,phase,[hi]*part.k)))
    a.out.mkdir(parents=True,exist_ok=True)
    result=dict(object=a.id,name=obj['name'],mass_g=mass*1000,mu=mu,mu_hat=mu_hat,
      snapshot='same as legacy replay',controller='equal; varying post-allocation force scale',
      damage_interval_N=[lo,hi],reset_audit=audit,rows=rows,
      limitations=['one grasp geometry; no success-rate inference',
                   'scaled force targets may exceed allocator fmax; actuator clipping still applies',
                   'offline synthetic damage uses region sums and 3 samples at 60 Hz',
                   'whole-robot friction changes and robot-table contacts may be affected'])
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    np.savez_compressed(a.out/f'{a.id}_trace.npz',phase=phase,region_F=r.log['region_F'],
                        fn=r.log['fn'],target=r.log['target'],has=r.log['has'])
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
