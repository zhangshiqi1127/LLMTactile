#!/usr/bin/env python3
"""CPU-only isolated import and settling of a resized pillow backup."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
import genesis as gs
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/risk_mvp/dataset48_soft_visual_v1/pillow_backup'
ap=argparse.ArgumentParser();ap.add_argument('--refined',action='store_true');ap.add_argument('--source-tets',action='store_true');args=ap.parse_args()
if args.refined and args.source_tets:raise ValueError('choose refined surface mesh or source tetrahedra')
report_file=out/('genesis_settle_source_tets.json' if args.source_tets else 'genesis_settle_refined.json' if args.refined else 'genesis_settle.json')
if report_file.exists():raise FileExistsError(report_file)
path=out/'pillow_surface.obj'
mesh=trimesh.load(path,force='mesh',process=True)
if not mesh.is_watertight or mesh.volume<=0:raise ValueError('invalid pillow surface')
gs.init(backend=gs.cpu,precision='64',logging_level='warning')
scene=gs.Scene(sim_options=gs.options.SimOptions(dt=1/300,substeps=1),
    fem_options=gs.options.FEMOptions(use_implicit_solver=True,floor_height=0.),show_viewer=False)
mass=.02
opt={'nobisect':False,'mindihedral':20} if args.refined else {}
if args.source_tets:
    import genesis.utils.element as elements
    source=np.load(out/'pillow_source_tets_scaled.npz')
    src_v,src_t=source['vertices_m'],source['tetrahedra']
    calls=[]
    def source_elements(surface_trimesh,tet_cfg):
        surface=np.asarray(surface_trimesh.vertices)
        distance,idx=cKDTree(src_v).query(surface)
        if len(set(idx))!=len(surface) or distance.max()>1e-6:
            raise ValueError('surface/source tetra vertex mapping mismatch')
        interior=np.setdiff1d(np.arange(len(src_v)),idx)
        old_to_new=np.empty(len(src_v),int)
        old_to_new[idx]=np.arange(len(idx))
        old_to_new[interior]=np.arange(len(idx),len(src_v))
        calls.append({'surface_vertices':len(surface),'max_mapping_error_m':float(distance.max())})
        return np.concatenate([surface,src_v[interior]]),old_to_new[src_t]
    original=elements.mesh_to_elements;elements.mesh_to_elements=source_elements
    try:
        obj=scene.add_entity(gs.morphs.Mesh(file=str(path),pos=(0,0,float(mesh.extents[2]/2+.001)),**opt),
            material=gs.materials.FEM.Elastic(E=10000.,nu=.2,rho=mass/mesh.volume,model='linear_corotated'))
    finally:elements.mesh_to_elements=original
    if len(calls)!=1:raise RuntimeError('source tetrahedra adapter was not applied exactly once')
else:
    obj=scene.add_entity(gs.morphs.Mesh(file=str(path),pos=(0,0,float(mesh.extents[2]/2+.001)),**opt),
        material=gs.materials.FEM.Elastic(E=10000.,nu=.2,rho=mass/mesh.volume,model='linear_corotated'))
scene.build()
def getv():return obj.get_state().pos.detach().cpu().numpy().reshape(-1,3)
t=obj.get_el2v().detach().cpu().numpy().astype(int).reshape(-1,4)
def volume6(v):
    p=v[t];d=p[:,1:]-p[:,:1]
    return np.einsum('ij,ij->i',np.cross(d[:,0],d[:,1]),d[:,2])
v0=getv();ref=volume6(v0)
if np.any(abs(ref)<1e-21):raise ValueError('degenerate imported tet')
sample=[]
for step in range(151):
    if step%5==0:
        v=getv();ratio=volume6(v)/ref
        sample.append({'step':step,'finite':bool(np.isfinite(v).all()),'min_volume_ratio':float(ratio.min()),
                       'inverted':int((ratio<0).sum()),'min_z_m':float(v[:,2].min())})
    if step<150:scene.step()
v1=getv()
report={'mass_kg':mass,'E_Pa':10000,'nu':.2,'duration_s':.5,'sample_hz':60,'refined_mesh':args.refined,
        'uses_source_tetrahedra_before_genesis_surface_split':args.source_tets,
        'source_tet_adapter_audit':calls if args.source_tets else None,
        'source_tetrahedra':329,'genesis_tetrahedra':len(t),'genesis_vertices':len(v0),
        'finite':all(x['finite'] for x in sample),'min_sampled_volume_ratio':min(x['min_volume_ratio'] for x in sample),
        'max_sampled_inverted':max(x['inverted'] for x in sample),
        'bbox_center_displacement_mm':((v1.mean(0)-v0.mean(0))*1000).tolist(),'samples':sample,
        'limitations':'E, nu borrowed from source example; 20 g mass arbitrary for resized object. '+('Source tets retained then split by Genesis; process-local internal adapter.' if args.source_tets else 'Genesis re-tetrahedralized the exported surface.')+' Floor only; no hand, grasp, friction or physical calibration.'}
report_file.write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='samples'},flush=True)
