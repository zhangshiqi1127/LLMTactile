#!/usr/bin/env python3
"""Initial single-pose FEM screening of the remaining four new soft assets."""
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1'
ids=['new_26','new_28','new_29','new_32']
params={o['id']:o for o in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects']}
history=[]
for oid in ids:
    obj=params[oid];dest=OUT/f'soft_expand_{oid}';log=OUT/f'soft_expand_{oid}.log'
    if dest.exists():
        summary=dest/'summary.json'
        d=json.loads(summary.read_text()) if summary.exists() else {}
        valid=bool(d.get('runs') and 'envs' in d['runs'][0])
        history.append({'id':oid,'status':'existing_complete' if valid else 'existing_pending_or_failed'})
    else:
        mu=obj['friction_mu']['value']; young=obj['softness']['young_modulus_kPa']
        cmd=[sys.executable,str(ROOT/'scripts/verify_48_soft_inversion.py'),
             '--shape',f'dataset48:{oid}','--E',str(1000*young),'--nu','0.35',
             '--mass-kg',str(obj['mass_g']['value']/1000),
             '--mu',str(mu*mu/.8),'--hand-mu','0.8','--force-sweep','0.5','1','1.5',
             '--offset','-0.0075','0.005','-0.0075','--no-render','--out',str(dest)]
        print('START',oid,flush=True)
        try:
            with log.open('w') as f:p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=420)
            summary=dest/'summary.json';d=json.loads(summary.read_text()) if summary.exists() else {}
            valid=bool(d.get('runs') and 'envs' in d['runs'][0])
            entry={'id':oid,'returncode':p.returncode,'status':'complete' if p.returncode==0 and valid else 'failed'}
        except subprocess.TimeoutExpired:
            entry={'id':oid,'status':'timeout_420s'}
        entry['log']=str(log.relative_to(ROOT));history.append(entry)
        print('DONE',oid,entry['status'],flush=True)
    (OUT/'soft_expansion_progress.json').write_text(json.dumps({'planned':ids,'runs':history},indent=2)+'\n')
