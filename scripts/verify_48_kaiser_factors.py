#!/usr/bin/env python3
"""One-factor-at-a-time follow-up to a failed Kaiser soft comparison."""
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/kaiser_factors'


def main():
    prior=json.loads((ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/kaiser_legacy_replay/comparison.json').read_text())
    cfg=json.loads((ROOT/prior['provenance']).read_text())['config']
    obj=next(x for x in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects'] if x['id']=='bread_kaiser')
    old_force=prior['legacy_record']['force_N'];offset=prior['exact_offset_m']
    common=[sys.executable,str(ROOT/'scripts/verify_48_soft_contact_pilot.py'),
       '--shape',cfg['shape'],'--nu',str(cfg['nu']),'--force-sweep',str(old_force),
       '--offset',*map(str,offset),'--no-render','--backend','gpu']
    oldE=str(cfg['E'][0]);oldrho=str(cfg['rho']);oldmu=str(cfg['mu'])
    newE=str(obj['softness']['young_modulus_kPa']*1000);newmass=str(obj['mass_g']['value']/1000)
    newmu=str(obj['friction_mu']['value'])
    cases=[('E_only',['--E',newE,'--rho',oldrho,'--mu',oldmu,'--hand-mu',oldmu]),
           ('mu_only',['--E',oldE,'--rho',oldrho,'--mu',newmu,'--hand-mu',newmu]),
           ('mass_only',['--E',oldE,'--mass-kg',newmass,'--mu',oldmu,'--hand-mu',oldmu])]
    OUT.mkdir(parents=True,exist_ok=True);results=[]
    for name,args in cases:
        d=OUT/name
        if d.exists():raise FileExistsError(d)
        with (OUT/f'{name}.log').open('w') as log:
            p=subprocess.run(common+args+['--out',str(d)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        item=dict(case=name,returncode=p.returncode)
        if (d/'summary.json').exists():item['result']=json.loads((d/'summary.json').read_text())['runs'][0]
        results.append(item);(OUT/'progress.json').write_text(json.dumps(results,indent=2)+'\n')
        if p.returncode or 'result' not in item or 'error' in item['result']:raise RuntimeError(f'{name} failed')
    (OUT/'comparison.json').write_text(json.dumps(dict(cases=results,old_baseline=str((ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/kaiser_legacy_replay/comparison.json').relative_to(ROOT)),
      caveats=['one old grasp pose per condition', 'same old mesh and historical Poisson ratio',
               'controlled E/assigned density/friction, one condition each; no statistical attribution']),indent=2)+'\n')
    print('WROTE',OUT/'comparison.json',flush=True)


if __name__=='__main__':main()
