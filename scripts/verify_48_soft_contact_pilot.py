#!/usr/bin/env python3
"""Run the existing soft grasp diagnostic on an isolated 48-object FEM mesh.

This adapts only the mesh loader in process; existing runtime and source assets
remain unchanged. All simulator and controller options stay explicit in the
normal soft_grasp command line.
"""
import sys
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risk_mvp import soft_grasp

original_loader=soft_grasp.object_mesh
def load_mesh(a):
    if not a.shape.startswith('dataset48:'):
        return original_loader(a)
    ident=a.shape.split(':',1)[1]
    if ident not in {'new_25','new_26','new_26_smooth','new_27','new_28','new_29','new_30','new_30_solid','new_30_smooth','new_30_smooth32','new_31','new_32','new_32_smooth','bread_kaiser',
                     'bread_braid','bread_sesame_ring','bread_cinnamon_roll'}:
        raise ValueError(f'unsupported isolated pilot asset: {ident}')
    if ident == 'new_30_solid':
        path=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_solid_candidate/jelly_solid_candidate.obj'
    elif ident == 'new_30_smooth':
        path=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_candidate_v3/jelly_smooth.obj'
    elif ident == 'new_30_smooth32':
        path=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1/jelly_smooth_32/jelly_smooth.obj'
    elif ident == 'new_32_smooth':
        path=ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/stress_ball_smooth/stress_ball.obj'
    elif ident == 'new_26_smooth':
        path=ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/sponge_smooth/sponge.obj'
    else:
        path=ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes'/ident/'fem_candidate_surface.obj'
    mesh=trimesh.load(path,force='mesh',process=True)
    if not mesh.is_watertight or not np.isfinite(mesh.vertices).all():
        raise ValueError(f'candidate FEM surface invalid: {path}')
    if mesh.volume < 0: mesh.invert()
    if mesh.volume <= 0: raise ValueError(f'nonpositive FEM volume: {path}')
    lo,hi=mesh.bounds.copy()
    mesh.apply_translation(-(lo+hi)/2)
    print(f'dataset48 object {ident}: mesh={path} volume={mesh.volume:.9g} m3 '
          f'extents_mm={np.round(mesh.extents*1000,2).tolist()}',flush=True)
    return mesh,float((hi-lo)[2]/2)

soft_grasp.object_mesh=load_mesh
if __name__=='__main__':soft_grasp.main()
