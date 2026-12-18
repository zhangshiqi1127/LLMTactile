#!/usr/bin/env python3
"""Independent successful-bread comparison: old mesh, then new parameters.

Reconstruct the random old palm offset from the archived seed. v8 surface mesh
is an additional case and may differ geometrically from the legacy voxel mesh.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def valid_json(value):
    if isinstance(value,float) and not math.isfinite(value):
        return '+Infinity' if value>0 else '-Infinity' if value<0 else 'NaN'
    if isinstance(value,dict):return {k:valid_json(v) for k,v in value.items()}
    if isinstance(value,list):return [valid_json(v) for v in value]
    return value


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--id',required=True,choices=['bread_kaiser','bread_braid','bread_sesame_ring','bread_cinnamon_roll'])
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args(); dest=a.out/a.id
    if dest.exists(): raise FileExistsError(dest)
    obj=next(x for x in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects'] if x['id']==a.id)
    oldrows=[json.loads(s) for s in (ROOT/'outputs/risk_mvp/soft_collect_b1/records.jsonl').read_text().splitlines()]
    successes=[x for x in oldrows if x['object']==a.id and x['safe_success']]
    selection='archived held-and-force-safe sample'
    if not successes:
        successes=[x for x in oldrows if x['object']==a.id and x['held']]
        selection='archived held sample; old virtual force threshold triggered'
    if not successes:raise ValueError('no historical held sample available')
    old=min(successes,key=lambda x:abs(x['mass_g']-obj['mass_g']['value']))
    source=ROOT/'outputs/risk_mvp/soft_collect_b1'/f"inst{old['instance']:04d}"/'summary.json'
    d=json.loads(source.read_text()); cfg=d['config']; env=d['runs'][0]['envs'][old['env']]
    if not env['success'] or env['force_N']!=old['force_N']:
        raise ValueError('historical grasp and summary disagree')
    rng=np.random.default_rng(cfg['seed'])
    offsets=[np.asarray(cfg['offset'])+rng.uniform(-1,1,3)*cfg['jitter_mm']/1000 for _ in cfg['force_sweep']]
    offset=offsets[old['env']]
    if not np.allclose(offset*1000,old['offset_mm'],atol=.051):
        raise ValueError('reconstructed offset does not match archived rounded offset')
    common=[sys.executable,str(ROOT/'scripts/verify_48_soft_contact_pilot.py'),
        '--nu',str(cfg['nu']),'--force-sweep',str(old['force_N']),'--offset',*map(str,offset),
        '--no-render','--backend','gpu']
    new=['--E',str(obj['softness']['young_modulus_kPa']*1000),'--mass-kg',str(obj['mass_g']['value']/1000),
         '--mu',str(obj['friction_mu']['value']),'--hand-mu',str(obj['friction_mu']['value'])]
    cases=[('legacy',['--shape',cfg['shape'],'--E',str(cfg['E'][0]),'--rho',str(cfg['rho']),
                      '--mu',str(cfg['mu']),'--hand-mu',str(cfg['hand_mu'])]),
           ('v8_parameters_old_mesh',['--shape',cfg['shape']]+new),
           ('v8_parameters_candidate_mesh',['--shape',f'dataset48:{a.id}']+new)]
    dest.mkdir(parents=True);results=[]
    for name,args in cases:
        case_dir=dest/name
        with (dest/f'{name}.log').open('w') as log:
            p=subprocess.run(common+args+['--out',str(case_dir)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        item=dict(case=name,returncode=p.returncode)
        if (case_dir/'summary.json').exists():
            r=json.loads((case_dir/'summary.json').read_text())['runs'][0]
            item['result']=r
        results.append(item)
        (dest/'progress.json').write_text(json.dumps(results,indent=2)+'\n')
        if p.returncode or 'result' not in item or 'error' in item['result']:
            raise RuntimeError(f'case {name} failed; see log')
    (dest/'comparison.json').write_text(json.dumps(valid_json(dict(object=a.id,old_record=old,selection=selection,
        original_summary=str(source.relative_to(ROOT)),exact_offset_m=offset.tolist(),cases=results,
        limitations=['one archived pose and force, not joint-trajectory replay',
                     'old 12 environments vs current single environment',
                     'nu remains historical; v8 has no user-reviewed poisson value',
                     'candidate mesh changes geometry as well as parameters'])),allow_nan=False,indent=2)+'\n')
    print('WROTE',dest/'comparison.json',flush=True)


if __name__=='__main__':main()
