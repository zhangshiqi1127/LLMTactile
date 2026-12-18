#!/usr/bin/env python3
"""Compare whole-robot vs distal-finger-only friction in isolated scenes.

Both use identical object mass, object friction, and distal finger friction.
The latter retains the robot's baseline friction on all other links. A contact
audit records loads on other robot links and on the table, so this isn't
silently treated as an equivalent contact model.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.dataset48_parameter_guard import install_post_reset_guard
from risk_mvp.appearance import canonical_partition
from risk_mvp.episode import TrialConfig,run_trial
from risk_mvp.scene import BASE_FRICTION,GraspScene


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--id',required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();dst=a.out/f'{a.id}.json'
    if dst.exists():raise FileExistsError(dst)
    obj=next(x for x in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects'] if x['id']==a.id)
    snapdir=ROOT/'outputs/risk_mvp/snapshots';snap=json.loads((snapdir/f'{a.id}.json').read_text());part,_=canonical_partition(a.id,snapdir)
    mass=obj['mass_g']['value']/1000;mu=obj['friction_mu']['value'];n=4
    sc=GraspScene(a.id,n,backend='gpu');audit=install_post_reset_guard(sc,[mass]*n,[mu]*n)
    guarded_restore=sc.restore;scope_audit={};monitor=[]
    def scoped_restore(snapshot):
        guarded_restore(snapshot)
        # Env 0/2 = original whole robot; env 1/3 = baseline for every
        # non-distal link. All three distal links retain the requested mu.
        ratios=np.ones((n,sc.robot.n_links));ratios[[0,2],:]=mu/BASE_FRICTION
        distal=[sc.finger_link[f].idx_local for f in ('thumb','index','middle')]
        ratios[:,distal]=mu/BASE_FRICTION
        sc.robot.set_friction_ratio(ratios,np.arange(sc.robot.n_links))
        other=next(x for x in sc.robot.links if x.n_geoms>0 and x.idx_local not in distal)
        other_ratio=np.asarray(sc.obj._solver.get_geoms_friction_ratio([other.geom_start]).cpu()).reshape(n,-1)[:,0]
        if not np.allclose(other_ratio,[mu/BASE_FRICTION,1,mu/BASE_FRICTION,1],rtol=1e-5):
            raise RuntimeError('non-finger link scope did not apply')
        for f in ('thumb','index','middle'):
            link=sc.finger_link[f];v=np.asarray(sc.obj._solver.get_geoms_friction_ratio([link.geom_start]).cpu()).reshape(n,-1)[:,0]
            if not np.allclose(v,mu/BASE_FRICTION,rtol=1e-5):raise RuntimeError('distal friction mismatch')
        scope_audit.update(nonfinger_example_link=other.name,nonfinger_ratio=other_ratio.tolist(),
                           distal_link_local_indices=distal)
    sc.restore=scoped_restore
    finger_contacts=sc.finger_contacts
    def monitored_contacts():
        r=finger_contacts();monitor.append((r['other_robot_obj_N'].copy(),r['table_robot_N'].copy()));return r
    sc.finger_contacts=monitored_contacts
    cfg=TrialConfig(mu_hat=min(.35,.8*mu),safety=2.)
    r=run_trial(sc,snap,part,['equal']*n,np.full((n,part.k),1e6),cfg,mass_kg=np.full(n,mass))
    other=np.stack([x[0] for x in monitor]);table=np.stack([x[1] for x in monitor]);rows=[]
    for i in range(n):
        rows.append(dict(scope='all_robot' if i%2==0 else 'distal_only',replicate=i//2,
            held=bool(not r.dropped[i]),lifted_mm=float(1000*r.log['lifted_m'][i]),
            max_region_N=float(r.log['region_F'][:,i,:].max()),
            max_other_robot_object_N=float(other[:,i].max()),max_robot_table_N=float(table[:,i].max())))
    a.out.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(dict(object=a.id,name=obj['name'],mu=mu,mass_g=mass*1000,rows=rows,
      reset_audit=audit,scope_audit=scope_audit,
      caveats=['same pose; 2 paired environments are not independent real-world trials',
       'distal-only option can alter other robot-object contact friction',
       'normal force summaries use force-vector magnitudes for other link/table contact']),ensure_ascii=False,indent=2)+'\n')
    print('WROTE',dst,flush=True)


if __name__=='__main__':main()
