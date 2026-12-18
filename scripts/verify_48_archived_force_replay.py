#!/usr/bin/env python3
"""Replay archived 30 Hz finger-force targets on the old scripted arm lift.

Joint positions were not archived. At 60 Hz, intermediate target values are
linearly interpolated from stored float16 samples. The closed-loop controller
still responds to the new physical state. This is not exact joint-trajectory
playback, but keeps the archived force schedule fixed across all branches.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.dataset48_parameter_guard import install_post_reset_guard
from scripts.verify_48_legacy_replay import judgment
from risk_mvp.appearance import canonical_partition
from risk_mvp.episode import TrialConfig,run_trial
from risk_mvp.force_ctrl import BatchForceController
from risk_mvp.scene import GraspScene


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--id',required=True);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--backend',default='gpu');a=ap.parse_args(); dest=a.out/f'{a.id}.json'
    if dest.exists():raise FileExistsError(dest)
    prior=json.loads((ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/replay'/f'{a.id}.json').read_text())
    old=prior['historical_record'];obj=next(x for x in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects'] if x['id']==a.id)
    data_path=ROOT/prior['historical_source'];trace_path=data_path.with_name(data_path.stem+'_traces.npz')
    z=np.load(trace_path);idx=old['trace_index']
    if int(z['env_index'][idx])!=idx:raise ValueError('archive trace_index and env_index disagree')
    old_target=np.asarray(z['target'][idx],float);recorded_phase=z['phase']
    cfg=TrialConfig(mu_hat=.5,safety=2.,min_safety=1.)
    total=cfg.settle_ticks+cfg.preload_ticks+cfg.lift_ticks+cfg.hold_ticks
    if len(old_target)!=(total+1)//2:raise ValueError('archived sample count incompatible with configured timeline')
    force=np.stack([np.interp(np.arange(total),2*np.arange(len(old_target)),old_target[:,f]) for f in range(3)],axis=1)
    newmass=obj['mass_g']['value']/1000
    masses=np.array([old['mass_kg'],old['mass_kg'],newmass,newmass]);mus=np.array([.8,old['mu'],.8,obj['friction_mu']['value']])
    labels=['old_mass_reset_mu_0.8','old_mass_recorded_mu','new_mass_mu_0.8','new_mass_new_mu']
    snapdir=ROOT/'outputs/risk_mvp/snapshots';snap=json.loads((snapdir/f'{a.id}.json').read_text());part,_=canonical_partition(a.id,snapdir)
    sc=GraspScene(a.id,4,backend=a.backend);audit=install_post_reset_guard(sc,masses,mus)
    original=BatchForceController.step; counter=[0]
    def fixed_targets(self,target_N,*args,**kwargs):
        t,f=divmod(counter[0],3);counter[0]+=1
        if t>=total:raise RuntimeError('unexpected force controller tick')
        return original(self,np.full(sc.E,force[t,f]),*args,**kwargs)
    BatchForceController.step=fixed_targets
    try:
        r=run_trial(sc,snap,part,['equal']*4,np.full((4,part.k),1e6),cfg,mass_kg=masses,scale=np.full(4,old['scale']))
    finally:BatchForceController.step=original
    phase=np.asarray(r.log['phase'])
    if not np.array_equal(phase[::2],recorded_phase):raise ValueError('recorded and replayed phases differ')
    if counter[0]!=total*3:raise ValueError('incomplete replay')
    lo,hi=obj['damage']['scenario_force_N'];rows=[]
    for i,label in enumerate(labels):
        F=r.log['region_F'][:,i,:]
        rows.append(dict(condition=label,mass_g=float(1000*masses[i]),mu=float(mus[i]),held=bool(not r.dropped[i]),
            lifted_mm=float(1000*r.log['lifted_m'][i]),relative_displacement_max_mm=float(r.log['obj_slip_mm'][:,i].max()),
            max_region_force_N=float(F.max()),legacy_damage=judgment(F,phase,old['thresholds_N']),
            v8_low=judgment(F,phase,[lo]*part.k),v8_mid=judgment(F,phase,[(lo+hi)/2]*part.k),
            v8_high=judgment(F,phase,[hi]*part.k)))
    out=dict(object=a.id,name=obj['name'],historical_source=prior['historical_source'],trace_source=str(trace_path.relative_to(ROOT)),
        historical_record=old,method='archived float16 force targets at 30 Hz; linear interpolation to 60 Hz; same scripted lift',
        n_ticks=total,reset_audit=audit,rows=rows,
        limitations=['not joint trajectory playback; robot feedback changes joint motion',
          'interpolated 30 Hz inputs can differ from original unrecorded samples',
          'one example/pose and one run per branch, not an estimate of success rate',
          'finger target controller and whole-hand friction differ from true real-world contact',
          'damage tests are virtual and region force can aggregate fingers'])
    a.out.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    np.savez_compressed(a.out/f'{a.id}_trace.npz',recorded_30hz_target=old_target,replayed_target=force,
        phase=phase,fn=r.log['fn'],region_F=r.log['region_F'],has=r.log['has'])
    print(json.dumps(out,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
