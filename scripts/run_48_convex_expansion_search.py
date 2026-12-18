#!/usr/bin/env python3
"""Run isolated initial pose/force screens for remaining new convex assets.

Sequential by object to limit GPU memory; individual failures are recorded.
These are rigid approximations, not verification of thin-wall deformation.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1'
covered={'new_02','new_06','new_17'}
rows=json.loads((OUT/'rigid_asset_coverage.json').read_text())
ids=[r['id'] for r in rows if r['single_convex_candidate'] and r['id'] not in covered]
history=[]
for oid in ids:
    dest=OUT/f'expand_{oid}'
    log=OUT/f'expand_{oid}.log'
    if dest.exists():
        history.append({'id':oid,'status':'skipped_existing'})
    else:
        cmd=[sys.executable,str(ROOT/'scripts/search_48_rigid_pose_force.py'),
             '--id',oid,'--grid-mm','7.5','--forces','0.75','1.5','3',
             '--out',str(dest)]
        print('START',oid,flush=True)
        with log.open('w') as f:
            p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        history.append({'id':oid,'returncode':p.returncode,
                        'status':'complete' if p.returncode==0 and (dest/'summary.json').exists() else 'failed',
                        'log':str(log.relative_to(ROOT))})
        print('DONE',oid,history[-1]['status'],flush=True)
    (OUT/'expansion_progress.json').write_text(json.dumps({'planned':ids,'runs':history},indent=2)+'\n')
