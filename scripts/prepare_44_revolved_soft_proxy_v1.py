#!/usr/bin/env python3
"""Fit smooth multi-section collision proxies; originals remain untouched."""
import argparse
import json
from pathlib import Path

import numpy as np
import tetgen
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT/'risk_mvp/assets/dataset_44_snapshot_v1'
parser=argparse.ArgumentParser()
parser.add_argument('--ids',nargs='+',default=['012_strawberry','new_06','ext_006_dragonfruit'])
parser.add_argument('--out',type=Path,default=ROOT/'outputs/risk_mvp/dataset44_revolved_soft_proxy_v1')
parser.add_argument('--source-override',type=Path)
parser.add_argument('--match-base-volume',action='store_true')
args=parser.parse_args();OUT=args.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
manifest = json.loads((SNAP/'manifest.json').read_text())
results=[]
for oid in args.ids:
    item=next(x for x in manifest['objects'] if x['id']==oid)
    base_src=SNAP/item['geometry_source_record']['surface_obj']
    if args.source_override and len(args.ids)!=1:raise ValueError('--source-override requires exactly one id')
    src=args.source_override.resolve() if args.source_override else base_src
    source=trimesh.load(src, force='mesh', process=True)
    target_volume=trimesh.load(base_src,force='mesh',process=True).volume if args.match_base_volume else source.volume
    low,high=source.bounds
    zs=np.linspace(low[2],high[2],26)
    profiles=[]
    for z in zs[1:-1]:
        section=source.section(plane_normal=[0,0,1],plane_origin=[0,0,z])
        if section is None or not section.discrete:
            raise ValueError(f'{oid} missing section {z}')
        points=np.concatenate(section.discrete)
        left,right=points[:,:2].min(axis=0),points[:,:2].max(axis=0)
        profiles.append(np.r_[(left+right)/2, (right-left)/2])
    profiles=np.array(profiles)
    profiles=gaussian_filter1d(profiles, sigma=.7, axis=0, mode='nearest')
    angles=np.linspace(0,2*np.pi,32,endpoint=False)
    vertices=[]
    for z, (cx,cy,rx,ry) in zip(zs[1:-1],profiles):
        vertices.extend(np.column_stack([cx+rx*np.cos(angles),cy+ry*np.sin(angles),np.full(32,z)]))
    bottom=len(vertices);vertices.append([*profiles[0,:2],zs[0]])
    top=len(vertices);vertices.append([*profiles[-1,:2],zs[-1]])
    faces=[]
    for i in range(32):faces.append([bottom,(i+1)%32,i])
    for ring in range(len(profiles)-1):
        for i in range(32):
            a=ring*32+i;b=ring*32+(i+1)%32;c=(ring+1)*32+i;d=(ring+1)*32+(i+1)%32
            faces.extend([[a,b,d],[a,d,c]])
    last=(len(profiles)-1)*32
    for i in range(32):faces.append([last+i,last+(i+1)%32,top])
    proxy=trimesh.Trimesh(vertices=vertices,faces=faces,process=True)
    if proxy.volume < 0:proxy.invert()
    assert proxy.is_watertight and proxy.volume>0
    # Preserve total volume and hence mass at the same supplied density.
    center=source.bounds.mean(axis=0);s=np.sqrt(target_volume/proxy.volume)
    proxy.apply_translation(-center);proxy.apply_scale([s,s,1]);proxy.apply_translation(center)
    dest=OUT/oid;dest.mkdir(exist_ok=True)
    surface=dest/'proxy_surface.obj';proxy.export(surface)
    v,t,*_=tetgen.TetGen(np.asarray(proxy.vertices,dtype=np.float64),np.asarray(proxy.faces,dtype=np.int32)).tetrahedralize(switches='pq1.5/10a0.00000005Q')
    v=np.asarray(v);t=np.asarray(t);el=v[t];vol=np.einsum('ij,ij->i',np.cross(el[:,1]-el[:,0],el[:,2]-el[:,0]),el[:,3]-el[:,0])/6
    assert (vol>0).all()
    tet=dest/'proxy_tets.npz';np.savez_compressed(tet,vertices_m=v,tetrahedra=t)
    np.random.seed(31415);a=source.sample(12000);b=proxy.sample(12000)
    err=max(np.quantile(cKDTree(a).query(b)[0],.95),np.quantile(cKDTree(b).query(a)[0],.95))*1000
    stats={'id':oid,'method':'24 horizontal sections; elliptical outlines, 32 segments, smoothed; xy scaled to match original volume',
       'source_bbox_mm':(source.extents*1000).tolist(),'proxy_bbox_mm':(proxy.extents*1000).tolist(),
       'source_volume_cm3':source.volume*1e6,'target_volume_cm3':target_volume*1e6,'proxy_volume_cm3':proxy.volume*1e6,
       'source_path':str(src.relative_to(ROOT)),
       'approx_surface_sample_p95_mm':float(err),'tets':len(t),'min_tet_volume_m3':float(vol.min()),
       'limitation':'Axis-aligned elliptical sections smooth protrusions/concavities; original visual kept separately. Not automatically adopted.'}
    (dest/'geometry_audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    item['geometry_source_record']['surface_obj']=str(surface.resolve())
    item['tetrahedral_candidate_path']=str(tet.resolve())
    results.append(stats)
    print(oid,'p95 mm',round(err,2),'bbox mm',np.round(proxy.extents*1000,1).tolist(),'tets',len(t),flush=True)
(OUT/'geometry_audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
(OUT/'diagnostic_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
