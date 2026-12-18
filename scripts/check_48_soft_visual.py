#!/usr/bin/env python3
"""Verify diagnostic artifacts and comparisons, not real-material validity."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/risk_mvp/dataset48_soft_visual_v1'
def read(p):return json.loads(p.read_text())

c=out/'cupcake_release_v2';d=np.load(c/'geometry_audit.npz');s=read(c/'summary.json')
assert s['runs'][0]['envs'][0]['success'] and d['direct_forces_N'].shape[1:]==(1,3)
assert set(d['frame_stages'])=={'grasp','lower','open','released'}
assert np.isfinite(d['frame_vertices']).all() and np.isfinite(d['direct_forces_N']).all()
assert (c/'grasp_release.gif').exists() and (c/'release_analysis.png').exists()
r=read(c/'release_analysis.json');assert r['released_contact_max_N']<1e-8

def check(name):
    folder=out/name;m=read(folder/'geometry_audit.json');a=np.load(folder/'geometry_audit.npz')
    assert len(m['best'])==3 and np.isfinite(a['volume_rows']).all()
    for i,b in enumerate(m['best']):
        assert np.isclose(a['volume_rows'][a['volume_rows'][:,1]==i,2].min(),b['ratio'])
    assert m['shape']=='dataset48:new_30_smooth32' and np.isclose(m['mass_kg'],.218)
    assert m['E_Pa']==35000 and m['mu']==.35 and m['hand_mu']==.35
    return m,a
force,_=check('jelly_force');pose,_=check('jelly_pose');mesh,_=check('jelly_mesh25')
pose35,_=check('jelly_pose_force35')
assert force['mindihedral']==pose['mindihedral']==20 and mesh['mindihedral']==25
assert force['force_sweep']==mesh['force_sweep']==[1.5,2.5,3.5]
assert pose['force_sweep']==[2.5]*3 and len({tuple(x) for x in pose['offsets_m']})==3
assert pose35['force_sweep']==[3.5]*3 and pose35['offsets_m']==pose['offsets_m']
assert force['early_stopped'] and all(b['ratio']<.09 for b in force['best'])
assert (out/'jelly_force/worst_tet_env2.png').exists()
prior=read(out/'jelly_prior_onset.json');assert all(r['phase']=='close' for r in prior['rows'])
backup=read(out/'pillow_backup/genesis_settle_source_tets.json')
assert backup['uses_source_tetrahedra_before_genesis_surface_split']
assert len(backup['source_tet_adapter_audit'])==1 and backup['source_tet_adapter_audit'][0]['max_mapping_error_m']<1e-6
assert backup['finite'] and backup['max_sampled_inverted']==0
fallback=out/'pillow_backup_grasp'
pg=read(fallback/'geometry_audit.json');ps=read(fallback/'summary.json')
pa=read(fallback/'source_tet_adapter.json');pv=np.load(fallback/'geometry_audit.npz')['volume_rows']
assert pg['force_sweep']==[.5,1.,2.] and len(pa['calls'])==1 and pa['source_tets']==329
assert ps['runs'][0]['n_elements']==965 and len(ps['runs'][0]['envs'])==3
assert np.isfinite(pv).all() and int(pv[:,3].max())==0
print('PASS: release sequence, jelly controls and sampled data, source-tetra pillow import, settling and grasp artifacts')
