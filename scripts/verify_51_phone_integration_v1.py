#!/usr/bin/env python3
"""Validate 51-object manifest, asset provenance and physical unit conversions."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_mvp.frontend.phone15 import MANIFEST, SOFT_IDS, SPLIT_FILE

SNAP=ROOT/'risk_mvp/assets/dataset_44_snapshot_v1'
data=json.loads((ROOT/'docs/dataset_51_phone_reconstruction_v1.json').read_text())
old=json.loads((ROOT/'docs/dataset_43_genesis_repaired_v1.json').read_text())
oldmap={x['id']:x for x in old['objects']}
with (ROOT/'outputs/phone_assets_v1/parameters.csv').open(encoding='utf-8-sig',newline='') as f:
    rows={x['name']:x for x in csv.DictReader(f)}
objs=data['objects'];phone=[x for x in objs if x.get('source_package')]
assert len(objs)==51 and len({x['id'] for x in objs})==51 and len(phone)==15
assert len([x for x in phone if 'replaced_baseline' in x])==7
assert len([x for x in phone if 'replaced_baseline' not in x])==8
published=json.loads(MANIFEST.read_text())
assert published == json.loads((ROOT/'docs/dataset_51_confirmed_v1.json').read_text())
split=json.loads(SPLIT_FILE.read_text())
labels={x['id']:x for k in ('train','test') for x in split[k]}
assert (len(split['train']),len(split['test']),len(labels))==(12,3,15)
for manifest in (data,published):
    assert manifest['deformable_count']==sum(x['representation']=='deformable_candidate' for x in manifest['objects'])
    assert manifest['phone_integration']['simulation_policy']['soft_ids']==sorted(SOFT_IDS)
    entries={'ph_'+Path(o['source_package']).name.lower():o for o in manifest['objects'] if o.get('source_package')}
    assert entries.keys()==labels.keys()
    for sid,entry in entries.items():
        soft=sid in SOFT_IDS
        assert labels[sid]['deformable'] is soft and labels[sid]['dataset_id']==entry['id'],sid
        assert entry['representation']==('deformable_candidate' if soft else 'rigid_candidate'),sid
        for key in ('young_modulus_kPa','poisson_ratio'):
            assert (entry['parameters'][key] is not None)==soft,sid
        for src,key in ((entry,'tetrahedral_candidate_path'),(entry['asset_paths'],'tetrahedra_npz'),
                        (entry['geometry_source_record'],'tetrahedra_npz'),(entry['geometry_source_record'],'tetrahedra_sha256')):
            assert bool(src.get(key))==soft,sid

def resolve(value):
    p=Path(value)
    if p.is_absolute():return p
    return SNAP/p if (SNAP/p).is_file() else ROOT/p

for o in objs:
    if not o.get('source_package'):
        assert o==oldmap[o['id']],o['id']
        assert resolve(o['geometry_source_record']['path']).is_file()
        if o['representation']=='deformable_candidate':assert resolve(o['tetrahedral_candidate_path']).is_file()
        continue
    p=o['parameters'];folder=ROOT/o['source_package'];row=rows[folder.name]
    assert math.isclose(p['mass_g']['value'],float(row['mass_g']),abs_tol=1e-8)
    assert math.isclose(p['density_kg_m3']['value'],float(row['density_kg_m3']),rel_tol=1e-12)
    assert math.isclose(p['reference_friction']['value'],float(row['friction']),rel_tol=1e-12)
    assert p['xhand_contact_friction'] is None
    assert o['genesis_source_settings']==json.loads((folder/'genesis.json').read_text())
    for key,value in o['asset_paths'].items():
        if value is not None:assert resolve(value).is_file(),(o['id'],key,value)
    if 'replaced_baseline' in o:
        previous=o['replaced_baseline']['previous_record']
        assert previous==oldmap[o['id']]
        assert p['damage_force_N']['value']==previous['parameters']['damage_force_N']['value']
        assert p['damage_force_N']['transfer_status']=='legacy_range_transferred_unvalidated_for_new_instance'
    else:
        assert p['damage_force_N'] is None
    if o['representation']=='deformable_candidate':
        assert math.isclose(p['young_modulus_kPa']['value']*1000,float(row['E_Pa']),rel_tol=1e-12)
        assert math.isclose(p['poisson_ratio']['value'],float(row['nu']),rel_tol=1e-12)
        g=o['genesis_source_settings']
        assert math.isclose(math.sqrt(g['fem_material']['friction_mu']*g['hand_coup_friction']),
                            p['reference_friction']['value'],rel_tol=1e-12)
        tet=np.load(resolve(o['tetrahedral_candidate_path']))
        v,t=tet['vertices_m'],tet['tetrahedra'];e=v[t]
        vol=np.einsum('ij,ij->i',np.cross(e[:,1]-e[:,0],e[:,2]-e[:,0]),e[:,3]-e[:,0])/6
        assert np.isfinite(vol).all() and (vol>0).all()
        derived_mass=vol.sum()*p['density_kg_m3']['value']*1000
        assert math.isclose(derived_mass,p['mass_g']['value'],rel_tol=.001),(o['id'],derived_mass)

for f in data['phone_integration']['asset_files']:
    p=ROOT/f['path'];assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256'],p
assert 'ext_006_dragonfruit' not in {o['id'] for o in objs}
assert next(o for o in objs if o['id']=='new_03')['name']=='橘子'
assert all(any(o['id']==name for o in objs) for name in ['bread_braid','bread_kaiser','bread_sesame_ring','bread_cinnamon_roll','phone_mini_bread'])
print('PASS: 51 unique objects, 7 replacements and 8 additions, 3 phone FEM checks, split and release labels, all phone asset hashes, 36 prior objects unchanged.')
