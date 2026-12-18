#!/usr/bin/env python3
"""Check that completed isolated scans used intended physical parameters."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1'
objs={x['id']:x for x in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects']}
results=[]
for p in sorted(OUT.glob('*/summary.json')):
    d=json.loads(p.read_text());folder=p.parent.name
    if 'object' in d and 'reset_audit' in d and d['object'] in objs:
        o=objs[d['object']];a=d['reset_audit'];expected=o['mass_g']['value']/1000
        mu=d['mu'];mass=np.asarray(a.get('mass_kg',[]));pairs=a.get('effective_contact_mu_all_geom_pairs',{})
        okmass=bool(len(mass) and np.allclose(mass,expected,rtol=1e-5,atol=1e-6))
        okmu=bool(pairs and all(np.allclose(np.asarray(v),mu,atol=1e-5) for v in pairs.values()))
        counterfactual=folder=='tomato_can_mu08_control'
        okcandidate=bool(counterfactual or np.isclose(mu,o['friction_mu']['value']))
        results.append(dict(folder=folder,object=d['object'],kind='rigid',reset_count=a.get('restore_count'),
                            mass_readback_ok=okmass,contact_readback_ok=okmu,
                            candidate_mu_ok=okcandidate,counterfactual=counterfactual,
                            ok=okmass and okmu and okcandidate))
    elif 'config' in d and d.get('runs') and 'envs' in d['runs'][0]:
        cfg=d['config'];shape=cfg.get('shape','');oid=shape.split(':')[-1]
        if oid.startswith('new_30_'):oid='new_30'
        if oid not in objs:continue
        o=objs[oid];expected_mass=.218 if oid=='new_30' else o['mass_g']['value']/1000
        # The solver derives material density from this nominal mass and mesh volume.
        mass=float(d['runs'][0]['mass_g'])/1000
        mu=np.sqrt(float(cfg['mu'])*float(cfg['hand_mu']))
        okmass=bool(np.isclose(mass,expected_mass,rtol=1e-3,atol=1e-5))
        okmu=bool(np.isclose(mu,o['friction_mu']['value'],atol=.005))
        E=float(d['runs'][0]['E']); Eref=o['softness']['young_modulus_kPa']*1000
        okE=bool(np.isclose(E,Eref))
        results.append(dict(folder=folder,object=oid,kind='soft',nominal_mass_ok=okmass,
                            effective_finger_mu_ok=okmu,E_ok=okE,
                            FEM_poisson_ratio=cfg['nu'],caveat='mu calculation is configured coupling, not a real-world measurement',
                            ok=okmass and okmu and okE))
bad=[x for x in results if not x['ok']]
(OUT/'parameter_readback_audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'checked':len(results),'issues':bad},ensure_ascii=False))
if bad:raise SystemExit(1)
