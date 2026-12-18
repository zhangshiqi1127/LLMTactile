#!/usr/bin/env python3
"""Prepare an isolated, watertight *approximate* solid jelly candidate.

The original visual has open mesh boundaries; horizontal sections have one
closed outer outline at the sampling heights. Rasterizing and filling each
section reconstructs a solid without changing the shared asset or v8 mass.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_solid_candidate'
SRC=ROOT/'risk_mvp/assets/expansion_48/visual_v1/30/visual.glb'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    mesh=trimesh.load(SRC,force='scene').to_geometry()
    lo,hi=mesh.bounds; pitch=.002
    x0,y0=lo[:2]-2*pitch
    nx,ny=(np.ceil((hi[:2]-lo[:2])/pitch).astype(int)+5).tolist()
    nz=int(np.ceil((hi[2]-lo[2])/pitch))
    occ=np.zeros((nx,ny,nz),dtype=bool)
    loops=[]
    previous=None
    # The open visual mesh has no closed outline in its bottommost sampling
    # layer. Copy the next available layer there, and fill only the outermost
    # loop when the decorative top contains nested outlines.
    pending_bottom=[]
    for k in range(nz):
        z=lo[2]+(k+.5)*(hi[2]-lo[2])/nz
        cut=mesh.section(plane_origin=[0,0,z],plane_normal=[0,0,1])
        contours=[] if cut is None else cut.discrete
        if not contours:
            if previous is not None:raise ValueError(f'missing non-bottom outline at layer {k}')
            pending_bottom.append(k)
            loops.append(dict(z_mm=round(float(z*1000),3),outline_count=0,method='copied from first closed slice'))
            continue
        points=max(contours,key=lambda p:np.ptp(p[:,0])*np.ptp(p[:,1]))
        if np.linalg.norm(points[0,:2]-points[-1,:2]) > pitch*.1:
            raise ValueError(f'open outline at layer {k}')
        coords=[(int(round((x-x0)/pitch)),int(round((y-y0)/pitch))) for x,y in points[:,:2]]
        img=Image.new('1',(nx,ny),0)
        ImageDraw.Draw(img).polygon(coords,fill=1)
        occ[:,:,k]=np.asarray(img,dtype=bool).T
        if previous is None:
            for bottom in pending_bottom:occ[:,:,bottom]=occ[:,:,k]
        previous=k
        loops.append(dict(z_mm=round(float(z*1000),3),outline_count=len(contours),
                          method='filled largest closed outline',occupied_pixels=int(occ[:,:,k].sum())))
    solid=trimesh.voxel.ops.matrix_to_marching_cubes(occ,pitch=pitch)
    slo,shi=solid.bounds
    # Align reconstructed physical size to the accepted visual bbox.
    solid.apply_translation(-slo)
    solid.apply_scale((hi-lo)/(shi-slo))
    solid.apply_translation(lo)
    if solid.volume < 0:solid.invert()
    assert solid.is_watertight and solid.volume>0
    # Try simplification for a tractable diagnostic candidate, but retain the
    # original reconstruction if topology, volume or dimensions change too far.
    raw_faces=len(solid.faces);raw_volume=float(solid.volume)
    simplified=solid.simplify_quadric_decimation(face_count=5000)
    simplified.merge_vertices()
    trimesh.repair.fill_holes(simplified)
    if simplified.volume < 0:simplified.invert()
    if (simplified.is_watertight and abs(simplified.volume/raw_volume-1)<=.02 and
            np.max(np.abs(simplified.extents-(hi-lo)))<=.001):
        solid=simplified
    path=OUT/'jelly_solid_candidate.obj';solid.export(path)
    old=trimesh.load(ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes/new_30/fem_candidate_surface.obj',force='mesh')
    result=dict(source=str(SRC.relative_to(ROOT)),surface=str(path.relative_to(ROOT)),pitch_mm=pitch*1000,
      layer_count=nz,visual_watertight=bool(mesh.is_watertight),solid_watertight=bool(solid.is_watertight),
      solid_volume_cm3=float(solid.volume*1e6),old_shell_volume_cm3=float(old.volume*1e6),
      raw_faces=raw_faces,simplified_faces=int(len(solid.faces)),raw_solid_volume_cm3=raw_volume*1e6,
      convex_hull_volume_cm3=float(mesh.convex_hull.volume*1e6),
      bbox_mm=(solid.extents*1000).tolist(),slices=loops,
      note='Slice-filled outer outline, nested loops filled; missing bottom layers copied when present. Approximation, not a scanned interior. Original assets and mass unchanged; Genesis behavior is not calibrated.')
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='slices'},ensure_ascii=False))

if __name__=='__main__':main()
