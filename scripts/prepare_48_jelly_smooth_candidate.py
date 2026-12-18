#!/usr/bin/env python3
"""Create a smooth, solid axisymmetric jelly proxy from the section areas.

The previous reconstructed surface has many small facets; this is a separate
geometry for numerical diagnostics, not a reconstruction of internal material
or an automatic replacement for the visual asset.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
import trimesh

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_solid_candidate/jelly_solid_candidate.obj'
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_candidate_v3'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sections',type=int,default=64)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    if args.sections<16:raise ValueError('at least 16 sections required')
    args.out=args.out.resolve()
    m=trimesh.load(SRC,force='mesh',process=True)
    if not m.is_watertight or m.volume<=0:raise ValueError('invalid source surface')
    lo,hi=m.bounds;height=hi[2]-lo[2]
    zs=np.linspace(lo[2]+1e-5,hi[2]-1e-5,19);r=[]
    for z in zs:
        cut=m.section([0,0,1],[0,0,z])
        if cut is None:raise ValueError(f'missing section at {z}')
        areas=[]
        for p in cut.discrete:
            x,y=p[:,0],p[:,1]
            areas.append(abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))/2)
        if not areas:raise ValueError('no section contours')
        r.append(np.sqrt(max(areas)/np.pi))
    r=gaussian_filter1d(np.array(r),.65,mode='nearest')
    zs[0]=lo[2];zs[-1]=hi[2]
    r*=((hi[0]-lo[0])/2)/r.max()
    r[0]=r.max()  # retain the widest section at the bottom through tapering
    # Preserve the maximum diameter while matching the reconstructed volume:
    # taper other sections smoothly, then solve for the taper magnitude.
    weights=1-np.exp(-(zs-zs[0])/.004)
    angular=args.sections*np.sin(2*np.pi/args.sections)/2
    scale_y=(hi[1]-lo[1])/(hi[0]-lo[0])
    def estimated_volume(beta):
        v=r*(1-beta*weights)
        return scale_y*angular*np.sum(np.diff(zs)*(v[:-1]**2+v[:-1]*v[1:]+v[1:]**2)/3)
    beta=brentq(lambda x:estimated_volume(x)-m.volume,0,.3)
    r*=1-beta*weights
    # Sample both planar caps radially so TetGen does not receive a very thin
    # triangle fan. The profile is revolved around z and individually scaled in y.
    bottom=[(x,zs[0]) for x in np.linspace(0,r[0],9)]
    side=list(zip(r[1:],zs[1:]))
    top=[(x,zs[-1]) for x in np.linspace(r[-1],0,8)[1:]]
    proxy=trimesh.creation.revolve(np.asarray(bottom+side+top),sections=args.sections)
    if proxy.volume<0:proxy.invert()
    proxy.apply_scale([1,(hi[1]-lo[1])/(hi[0]-lo[0]),1])
    proxy.apply_translation([0,0,-proxy.bounds[0,2]])
    if not proxy.is_watertight or proxy.volume<=0:raise ValueError('invalid smooth surface')
    args.out.mkdir(parents=True,exist_ok=True); path=args.out/'jelly_smooth.obj'
    if path.exists():raise FileExistsError(path)
    proxy.export(path)
    record=dict(source=str(SRC.relative_to(ROOT)),surface=str(path.relative_to(ROOT)),
       method='horizontal contour-area equivalent radii; smoothed, revolved, cap subdivision; bbox and volume matched',
       caveat='axisymmetric approximation, not actual interior reconstruction or calibrated physical object',
       source_volume_cm3=float(m.volume*1e6),volume_cm3=float(proxy.volume*1e6),
       volume_ratio=float(proxy.volume/m.volume),bbox_mm=(proxy.extents*1000).tolist(),
       watertight=bool(proxy.is_watertight),vertices=len(proxy.vertices),faces=len(proxy.faces),
       mass_218g_implied_density_kg_m3=float(.218/proxy.volume),taper_beta=float(beta),sections=args.sections)
    (args.out/'geometry.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
