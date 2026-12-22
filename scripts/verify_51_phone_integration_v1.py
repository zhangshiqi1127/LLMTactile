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
from risk_mvp.frontend.phone15 import PHONE19_MANIFEST as MANIFEST, PHONE19_SOFT_IDS, SPLIT_FILE, phone_objects

SNAP=ROOT/'risk_mvp/assets/dataset_44_snapshot_v1'
data=json.loads((ROOT/'docs/dataset_51_phone_reconstruction_v1.json').read_text())
old=json.loads((ROOT/'docs/dataset_43_genesis_repaired_v1.json').read_text())
oldmap={x['id']:x for x in old['objects']}
with (ROOT/'outputs/phone_assets_v1/parameters.csv').open(encoding='utf-8-sig',newline='') as f:
    rows={x['name']:x for x in csv.DictReader(f)}
objs=data['objects'];phone=[x for x in objs if x.get('source_package')]
assert len(objs)==51 and len({x['id'] for x in objs})==51 and len(phone)==19
assert len([x for x in phone if 'replaced_baseline' in x])==11
assert len([x for x in phone if 'replaced_baseline' not in x])==8
published=json.loads(MANIFEST.read_text())
assert published == json.loads((ROOT/'docs/dataset_51_confirmed_v1.json').read_text())
split=json.loads(SPLIT_FILE.read_text())
labels={x['id']:x for k in ('train','test') for x in split[k]}
assert (len(split['train']),len(split['test']),len(labels))==(12,3,15)
added = {'ph_mug':'teacup','ph_icecream_cone':'new_15','ph_shampoo_bottle':'new_21','ph_tofu':'new_31'}
assert set(phone_objects(MANIFEST)) == labels.keys()
assert set(phone_objects(MANIFEST, include_unsplit=True)) == labels.keys() | added.keys()
for manifest in (data,published):
    assert manifest['deformable_count']==sum(x['representation']=='deformable_candidate' for x in manifest['objects'])
    assert manifest['phone_integration']['simulation_policy']['soft_ids']==sorted(PHONE19_SOFT_IDS)
    entries={'ph_'+Path(o['source_package']).name.lower():o for o in manifest['objects'] if o.get('source_package')}
    assert entries.keys()==labels.keys() | added.keys()
    assert set(manifest['phone_integration']['unsplit_ids'])==set(added.values())
    for sid,entry in entries.items():
        soft=sid in PHONE19_SOFT_IDS
        if sid in added:
            assert soft == (sid == 'ph_tofu') and added[sid]==entry['id']
        else:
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
    p=o['parameters'];folder=ROOT/o['source_package']
    if o['id'] in added.values():
        import trimesh
        paths=o['asset_paths']
        meta=json.loads((folder/'object.json').read_text())
        phys=json.loads((folder/'physics.json').read_text())
        m=trimesh.load(resolve(paths['closed_surface_ply']),process=False)
        assert m.is_volume and m.body_count==1 and m.euler_number==(0 if o['id']=='teacup' else 2)
        assert np.allclose(m.extents*1000,p['bbox_mm']['value'],atol=.01)
        for key in ('path','textured_obj','surface_obj'):
            model=trimesh.load(resolve(paths[key]),force='mesh',process=False)
            if key=='path': model.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2,[1,0,0]))
            if key!='surface_obj':
                assert model.visual.uv is not None and np.isfinite(model.visual.uv).all()
                image=model.visual.material.baseColorTexture if key=='path' else model.visual.material.image
                assert image is not None and image.size==(3072,1536)
            assert np.allclose(model.bounds,m.bounds,atol=1e-6)
            assert math.isclose(model.volume,m.volume,rel_tol=1e-4)
        assert phys['genesis']==o['genesis_source_settings']
        assert phys['measured_mass_kg']==meta['mass_g']/1000==phys['genesis']['mass_kg']
        assert math.isclose(m.volume*phys['genesis']['rigid_material']['rho'],phys['measured_mass_kg'])
        row=dict(mass_g=meta['mass_g'],density_kg_m3=meta['mass_g']/1000/m.volume,
                 E_Pa=phys['estimated'].get('E_Pa'),nu=phys['estimated'].get('nu'),
                 friction=oldmap[o['id']]['parameters']['reference_friction']['value'])
    else:
        row=rows[folder.name]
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
print('PASS: 51 unique objects, 11 replacements and 8 additions, 4 phone FEM checks, unchanged 12/3 split, 4 unsplit meshes, phone asset hashes, 32 prior objects unchanged.')
