#!/usr/bin/env python3
"""Isolated XHand snapshot lift: compare nominated vs legacy coefficient.

Diagnostic only: one pose, two deterministic environments, large dummy damage
thresholds, same candidate mass and same force allocator settings. Outputs are
not a dataset or a statistically meaningful success-rate comparison.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risk_mvp.appearance import canonical_partition
from risk_mvp.episode import TrialConfig, run_trial
from risk_mvp.scene import GraspScene

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--id',required=True,choices=['018_plum','glass_cup','005_tomato_soup_can'])
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--backend',default='gpu',choices=['gpu','cpu'])
    ap.add_argument('--run-tag',default='',help='Optional output suffix for independently stored repeats')
    ap.add_argument('--probe-only',action='store_true',help='Inspect reset and friction without running a grasp')
    a=ap.parse_args()
    if a.run_tag and not all(c.isalnum() or c in '_-' for c in a.run_tag):
        raise ValueError('run tag must contain only letters, digits, _ or -')
    params=json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())
    record=next(x for x in params['objects'] if x['id']==a.id)
    snapdir=ROOT/'outputs/risk_mvp/snapshots'
    snap=json.loads((snapdir/f'{a.id}.json').read_text())
    part,_=canonical_partition(a.id,snapdir)
    assert all(snap.get('touching_after_settle',{}).values())
    target=float(record['friction_mu']['value'])
    mus=np.array([target,.8],dtype=float)
    mass=float(record['mass_g']['value'])/1000
    sc=GraspScene(a.id,2,mass_kg=mass,backend=a.backend)
    sc.set_mass(np.repeat(mass,2))
    sc.set_friction(mus)
    # run_trial calls restore(), which resets the Genesis scene. In this
    # checkout the state includes per-geom friction ratios; setting friction
    # before restore would silently revert it. Audit the reset and reapply.
    original_restore=sc.restore
    reset_audit={}
    def restore_with_parameters(snapshot):
        geom=sc.obj.base_link.geom_start
        def ratio():
            return np.asarray(sc.obj._solver.get_geoms_friction_ratio([geom]).cpu()).reshape(2,-1)[:,0].tolist()
        reset_audit['object_ratio_before_reset']=ratio()
        original_restore(snapshot)
        reset_audit['object_ratio_after_reset']=ratio()
        sc.set_mass(np.repeat(mass,2))
        sc.set_friction(mus)
        reset_audit['object_ratio_after_reapply']=ratio()
        reset_audit['fingertip_ratio_after_reapply']={}
        for name in ('thumb','index','middle'):
            link=sc.finger_link[name]
            if link.geom_end<=link.geom_start:
                raise ValueError(f'no collision geometry on {name} distal link')
            vals=np.asarray(sc.obj._solver.get_geoms_friction_ratio([link.geom_start]).cpu()).reshape(2,-1)[:,0]
            reset_audit['fingertip_ratio_after_reapply'][name]=vals.tolist()
            assert np.allclose(vals,mus/.8,rtol=1e-5,atol=1e-6)
        reset_audit['object_mass_kg_after_reapply']=np.asarray(sc.obj.get_mass().cpu()).reshape(-1).tolist()
        assert np.allclose(reset_audit['object_ratio_after_reapply'],mus/.8,rtol=1e-5,atol=1e-6)
        assert np.allclose(reset_audit['object_mass_kg_after_reapply'],mass,rtol=1e-5,atol=1e-6)
        object_base=float(sc.obj._solver.get_geoms_friction([geom]).cpu().reshape(-1)[0])
        reset_audit['object_base_friction']=object_base
        reset_audit['fingertip_base_friction']={}
        reset_audit['effective_contact_mu']={}
        for name in ('thumb','index','middle'):
            link=sc.finger_link[name]
            finger_base=float(sc.obj._solver.get_geoms_friction([link.geom_start]).cpu().reshape(-1)[0])
            reset_audit['fingertip_base_friction'][name]=finger_base
            effective=np.maximum(object_base*np.asarray(reset_audit['object_ratio_after_reapply']),
                                 finger_base*np.asarray(reset_audit['fingertip_ratio_after_reapply'][name]))
            reset_audit['effective_contact_mu'][name]=effective.tolist()
            assert np.allclose(effective,mus,rtol=1e-5,atol=1e-6),f'{name}: {effective} != {mus}'
    sc.restore=restore_with_parameters
    if a.probe_only:
        sc.restore(snap)
        a.out.mkdir(parents=True,exist_ok=True)
        (a.out/f'{a.id}_contact_mu_probe.json').write_text(json.dumps(reset_audit,indent=2)+'\n')
        print(json.dumps(reset_audit),flush=True)
        return
    # Keep allocated cone identical and conservative across friction conditions.
    # Dummy thresholds suppress damage early-exit; force data is retained for
    # separate candidate interval comparison, NOT a real damage measurement.
    cfg=TrialConfig(mu_hat=.35,safety=2.,preload_ticks=60,lift_ticks=60,hold_ticks=90)
    res=run_trial(sc,snap,part,['equal']*2,np.full((2,part.k),1e6),cfg,mass_kg=np.repeat(mass,2))
    phase=np.asarray(res.log['phase']);held=phase=='hold'
    rows=[]
    for i,label in enumerate(['v8','legacy_mu_0.8']):
        fn=res.log['fn'][:,i,:]
        region=res.log['region_F'][:,i,:]
        rows.append(dict(condition=label,mu_requested=float(mus[i]),mass_g=1000*mass,
            held=bool(not res.dropped[i]),lifted_mm=float(1000*res.log['lifted_m'][i]),
            slip_max_mm=float(np.max(res.log['obj_slip_mm'][:,i])),
            rot_max_deg=float(np.max(res.log['obj_rot_deg'][:,i])),
            mean_hold_finger_N=np.mean(fn[held],axis=0).tolist(),
            max_region_force_N=float(np.max(region)),
            settle_peak_N=float(res.log['settle_peak_N'][i]),
            allocation_feasible_fraction=float(np.mean(res.log['alloc_ok'][:,i])),
            damage_interval_N=record['damage']['scenario_force_N']))
    a.out.mkdir(parents=True,exist_ok=True)
    result=dict(object=a.id,name=record['name'],config_source='docs/dataset_48_nominal_parameter_review_v8.json',
       experiment='2 environments, same original snapshot and v8 mass; chosen mu versus 0.8; no replication',
       limitations=['snapshot pre-existing and not re-searched','set_friction changes hand and object for entire scene',
        'one deterministic trajectory each is not a success rate','high dummy damage thresholds; no physical damage tested',
        'v8 mass differs from historical runs; allocator mu_hat=0.35 fixed','per-region force may sum multiple fingers'],
       reset_audit=reset_audit,rows=rows)
    stem=a.id+(f'_{a.run_tag}' if a.run_tag else '')
    (a.out/f'{stem}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    np.savez_compressed(a.out/f'{stem}_trace.npz',fn=res.log['fn'],ft=res.log['ft'],
        obj_slip_mm=res.log['obj_slip_mm'],region_F=res.log['region_F'],
        has=res.log['has'],phase=phase,lifted_m=res.log['lifted_m'])
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
