#!/usr/bin/env python3
"""Fit smoother but non-elliptical section contours for soft contact diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
import tetgen
import trimesh
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
SNAP=ROOT/'risk_mvp/assets/dataset_44_snapshot_v1'
parser=argparse.ArgumentParser()
parser.add_argument('--ids',nargs='+',default=['012_strawberry','new_06','ext_006_dragonfruit'])
parser.add_argument('--out',type=Path,default=ROOT/'outputs/risk_mvp/dataset44_polar_soft_proxy_v1')
parser.add_argument('--source-override',type=Path)
parser.add_argument('--match-base-volume',action='store_true')
parser.add_argument('--radial-blend',type=float,default=1.,help='0 elliptical, 1 full polar envelope')
args=parser.parse_args();OUT=args.out.resolve()
if not 0 <= args.radial_blend <= 1:raise ValueError('radial blend must be 0..1')
OUT.mkdir(parents=True,exist_ok=True)
manifest=json.loads((SNAP/'manifest.json').read_text())
results=[]
for oid in args.ids:
    item=next(x for x in manifest['objects'] if x['id']==oid)
    base_path=SNAP/item['geometry_source_record']['surface_obj']
    if args.source_override and len(args.ids)!=1:raise ValueError('--source-override requires exactly one id')
    source_path=args.source_override.resolve() if args.source_override else base_path
    source=trimesh.load(source_path,force='mesh',process=True)
    target_volume=trimesh.load(base_path,force='mesh',process=True).volume if args.match_base_volume else source.volume
    low,high=source.bounds
    zs=np.linspace(low[2],high[2],34)
    n_angle=48;theta=np.arange(n_angle)*2*np.pi/n_angle
    centers=[];radii=[]
    for z in zs[1:-1]:
        cut=source.section(plane_normal=[0,0,1],plane_origin=[0,0,z])
        if cut is None or not cut.discrete:raise ValueError(f'{oid} missing section {z}')
        pts=np.concatenate(cut.discrete)[:,:2];lo=pts.min(axis=0);hi=pts.max(axis=0);center=(lo+hi)/2
        delta=pts-center;ang=np.mod(np.arctan2(delta[:,1],delta[:,0]),2*np.pi);rad=np.linalg.norm(delta,axis=1)
        bins=np.floor(ang/(2*np.pi)*n_angle).astype(int)%n_angle
        values=np.full(n_angle,-np.inf);np.maximum.at(values,bins,rad);good=np.flatnonzero(np.isfinite(values))
        if len(good)<5:raise ValueError(f'insufficient section angles: {oid} {z}')
        xp=np.concatenate([good-n_angle,good,good+n_angle]);fp=np.tile(values[good],3)
        radii.append(np.interp(np.arange(n_angle),xp,fp));centers.append(center)
    radii=gaussian_filter(np.array(radii),sigma=(.7,1.0),mode=('nearest','wrap'))
    if args.radial_blend < 1:
        aa=np.max(np.abs(radii*np.cos(theta)[None,:]),axis=1)
        bb=np.max(np.abs(radii*np.sin(theta)[None,:]),axis=1)
        ell=1/np.sqrt((np.cos(theta)[None,:]/aa[:,None])**2+(np.sin(theta)[None,:]/bb[:,None])**2)
        radii=args.radial_blend*radii+(1-args.radial_blend)*ell
    centers=gaussian_filter1d(np.array(centers),sigma=.7,axis=0,mode='nearest')
    vertices=[]
    for z,c,r in zip(zs[1:-1],centers,radii):vertices.extend(np.column_stack([c[0]+r*np.cos(theta),c[1]+r*np.sin(theta),np.full(n_angle,z)]))
    bottom=len(vertices);vertices.append([*centers[0],zs[0]])
    top=len(vertices);vertices.append([*centers[-1],zs[-1]])
    faces=[]
    for i in range(n_angle):faces.append([bottom,(i+1)%n_angle,i])
    for ring in range(len(radii)-1):
        for i in range(n_angle):
            a=ring*n_angle+i;b=ring*n_angle+(i+1)%n_angle;c=(ring+1)*n_angle+i;d=(ring+1)*n_angle+(i+1)%n_angle
            faces.extend([[a,b,d],[a,d,c]])
    last=(len(radii)-1)*n_angle
    for i in range(n_angle):faces.append([last+i,last+(i+1)%n_angle,top])
    proxy=trimesh.Trimesh(vertices=vertices,faces=faces,process=True)
    if proxy.volume<0:proxy.invert()
    assert proxy.is_watertight and proxy.volume>0
    center=source.bounds.mean(axis=0);s=np.sqrt(target_volume/proxy.volume)
    proxy.apply_translation(-center);proxy.apply_scale([s,s,1]);proxy.apply_translation(center)
    dest=OUT/oid;dest.mkdir(exist_ok=True);surface=dest/'proxy_surface.obj';proxy.export(surface)
    v,t,*_=tetgen.TetGen(np.asarray(proxy.vertices,dtype=np.float64),np.asarray(proxy.faces,dtype=np.int32)).tetrahedralize(switches='pq1.5/10a0.00000005Q')
    v=np.asarray(v);t=np.asarray(t);el=v[t];vol=np.einsum('ij,ij->i',np.cross(el[:,1]-el[:,0],el[:,2]-el[:,0]),el[:,3]-el[:,0])/6
    assert (vol>0).all();tet=dest/'proxy_tets.npz';np.savez_compressed(tet,vertices_m=v,tetrahedra=t)
    np.random.seed(31415);a=source.sample(12000);b=proxy.sample(12000)
    err=max(np.quantile(cKDTree(a).query(b)[0],.95),np.quantile(cKDTree(b).query(a)[0],.95))*1000
    rec={'id':oid,'method':f'32 horizontal sections; 48 angle radial outline with 2D smoothing, elliptical blend {args.radial_blend:g}, and volume-preserving xy scale',
       'source_bbox_mm':(source.extents*1000).tolist(),'proxy_bbox_mm':(proxy.extents*1000).tolist(),
       'source_volume_cm3':source.volume*1e6,'target_volume_cm3':target_volume*1e6,'proxy_volume_cm3':proxy.volume*1e6,
       'source_path':str(source_path.relative_to(ROOT)),
       'approx_surface_sample_p95_mm':float(err),'tets':len(t),'min_tet_volume_m3':float(vol.min()),
       'limitation':'Smoothed polar envelopes; concavities and fine protrusions may be filled or lost. Not automatically adopted.'}
    (dest/'geometry_audit.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
    item['geometry_source_record']['surface_obj']=str(surface.resolve());item['tetrahedral_candidate_path']=str(tet.resolve())
    results.append(rec);print(oid,'p95 mm',round(err,2),'bbox',np.round(proxy.extents*1000,1).tolist(),'tets',len(t),flush=True)
(OUT/'geometry_audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
(OUT/'diagnostic_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
