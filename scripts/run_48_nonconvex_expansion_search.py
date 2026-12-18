#!/usr/bin/env python3
"""Screen single-piece nonconvex assets using forced convex decomposition.

Multi-part meal box and metal case are deliberately excluded: importing their
source parts as one rigid entity would make an unverified model.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1'
ids=['new_11','new_13','new_14','new_16','new_23','new_24']
history=[]
for oid in ids:
    dest=OUT/f'nonconvex_expand_{oid}'; log=OUT/f'nonconvex_expand_{oid}.log'
    if dest.exists():
        history.append({'id':oid,'status':'skipped_existing'})
    else:
        cmd=[sys.executable,str(ROOT/'scripts/search_48_rigid_pose_force.py'),
             '--id',oid,'--nonconvex','--grid-mm','7.5','--forces','0.5','1','1.5',
             '--out',str(dest)]
        print('START',oid,flush=True)
        try:
            with log.open('w') as f:p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=240)
            entry={'id':oid,'returncode':p.returncode,'status':'complete' if p.returncode==0 and (dest/'summary.json').exists() else 'failed'}
        except subprocess.TimeoutExpired:
            entry={'id':oid,'status':'timeout_240s'}
        entry['log']=str(log.relative_to(ROOT));history.append(entry)
        print('DONE',oid,entry['status'],flush=True)
    (OUT/'nonconvex_expansion_progress.json').write_text(json.dumps({'planned':ids,'runs':history,
        'excluded':{'new_12':'separate lid and container','new_22':'multiple source collision parts; motion not characterized'}},indent=2)+'\n')
