#!/usr/bin/env python3
"""Re-execute a later archived strawberry success from frontend O.

Uses the archived frontend N snapshot and reconstructs its first object's
seed-100 instances from the original sampler. Episode records lack per-sample
mass, friction, threshold and target traces, so these are reconstructed,
not proven historical runtime values. The old successful condition is first
checked against the archived outcome and mean force.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risk_mvp import collect as C
from risk_mvp.appearance import canonical_partition
from risk_mvp.episode import TrialConfig,run_trial
from risk_mvp.scene import GraspScene
from scripts.dataset48_parameter_guard import install_post_reset_guard
from scripts.verify_48_legacy_replay import judgment


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/strawberry_frontend')
    out=ap.parse_args().out
    if out.exists():raise FileExistsError(out)
    oid='012_strawberry';snapdir=ROOT/'outputs/risk_mvp/frontend_N/snapshots'
    snap=json.loads((snapdir/f'{oid}.json').read_text());part,info=canonical_partition(oid,snapdir)
    manifest=json.loads((ROOT/'outputs/risk_mvp/appearance/manifest.json').read_text())
    if info['fingerprint']!=manifest[oid]['partition']['fingerprint']:raise ValueError('partition mismatch')
    labels=json.loads((ROOT/'outputs/risk_mvp/vlm_cues/labels.json').read_text())
    a=SimpleNamespace(mu_hat=.5,safety=2.,min_safety=1.3,mass_range=None,mass_frac=[.5,.9],
        p_touched=.8,mu_range=[.5,.9],sigma=.5,scale_range=[1,1])
    hold=C.holdable_mass(snap,*C.hard_cone(a))
    inst,_=C.plan_object(oid,part,labels,8,0,np.random.default_rng(100),a,snap=snap,m_hold=hold)
    source=ROOT/'outputs/risk_mvp/frontend_O/seq/episodes.jsonl'
    oldrows=[json.loads(s) for s in source.read_text().splitlines()]
    rows=[r for r in oldrows if r['object']==oid and r['method']=='equal' and r['grasp']==0]
    if len(rows)!=8 or any(i['condition']!=r['condition'] for i,r in zip(inst,rows)):
        raise ValueError('reconstructed seed/conditions do not match archived rows')
    old=rows[0];sample=inst[0]
    assert old['success'] and sample['condition']=='plain'
    obj=next(x for x in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects'] if x['id']==oid)
    masses=np.array([sample['mass_kg'],sample['mass_kg'],obj['mass_g']['value']/1000,obj['mass_g']['value']/1000])
    mus=np.array([.8,sample['mu'],.8,obj['friction_mu']['value']])
    labels=['old_mass_reset_mu_0.8','old_mass_reconstructed_mu','new_mass_mu_0.8','new_mass_new_mu']
    sc=GraspScene(oid,4,backend='gpu');audit=install_post_reset_guard(sc,masses,mus)
    cfg=TrialConfig(mu_hat=.5,safety=2.,min_safety=1.3,oracle_margin_N=.25,fail_rot_deg=30.)
    res=run_trial(sc,snap,part,['equal']*4,np.full((4,part.k),1e6),cfg,mass_kg=masses)
    ph=np.asarray(res.log['phase']);low,high=obj['damage']['scenario_force_N'];results=[]
    for i,label in enumerate(labels):
        F=res.log['region_F'][:,i,:];fn=res.log['fn'][ph=='hold',i,:].mean(0)
        results.append(dict(condition=label,mass_g=float(1000*masses[i]),mu=float(mus[i]),
            held=bool(not res.dropped[i]),lifted_mm=float(1000*res.log['lifted_m'][i]),
            hold_fn_N=fn.tolist(),max_region_force_N=float(F.max()),
            alloc_ok_frac=float(res.log['alloc_ok'][:,i].mean()),
            legacy_damage=judgment(F,ph,sample['thresholds_N']),
            v8_low=judgment(F,ph,[low]*part.k),v8_mid=judgment(F,ph,[(low+high)/2]*part.k),
            v8_high=judgment(F,ph,[high]*part.k)))
    out.mkdir(parents=True)
    doc=dict(object=oid,historical_source=str(source.relative_to(ROOT)),historical_record=old,
      reconstructed_instance=dict(mass_kg=sample['mass_kg'],mu=sample['mu'],thresholds_N=sample['thresholds_N'],
        conditions_match_all_8=True,seed=100,instance=0,holdable_mass_kg=hold),
      snapshot=str((snapdir/f'{oid}.json').relative_to(ROOT)),reset_audit=audit,rows=results,
      caveats=['frontend O records lack mass, friction and target trajectory; reconstructed from defaults and seed',
        'condition matches do not prove all historical inputs or simulator versions',
        'current snapshot policy is rerun, not exact joint trajectory',
        'single trial per branch, and virtual damage is not physical damage'])
    (out/'comparison.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    np.savez_compressed(out/'trace.npz',fn=res.log['fn'],region_F=res.log['region_F'],phase=ph,has=res.log['has'])
    print('WROTE',out/'comparison.json',flush=True)


if __name__=='__main__':main()
