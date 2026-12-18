"""Offline mesh audit and uncalibrated candidate preparation. Does not run physics."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_48_build import records, OUT

# Hollow or strongly concave contact cannot be represented by one convex hull.
HOLLOW = {'paper_cup', 'glass_cup', 'teacup', 'new_10', 'new_11', 'new_12', 'new_13',
          'new_14', 'new_15', 'new_16', 'new_22', 'new_23', 'new_24'}
SOFT = {'bread_cinnamon_roll','bread_braid','bread_kaiser','bread_sesame_ring',
        *(f'new_{i:02}' for i in range(25,33))}

def write_msh(path, vertices, tets):
    with path.open('w') as f:
        f.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n' % len(vertices))
        for i, p in enumerate(vertices, 1):
            f.write('%d %.10g %.10g %.10g\n' % (i, *p))
        f.write('$EndNodes\n$Elements\n%d\n' % len(tets))
        for i, t in enumerate(tets, 1):
            f.write('%d 4 0 %d %d %d %d\n' % (i, *(t+1)))
        f.write('$EndElements\n')

def work(record):
    rid = record['id']
    dst = OUT/'meshes'/rid
    dst.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load(record['path'], force='scene', process=False)
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform)
        meshes.append(mesh)
    if not meshes:
        raise ValueError('no triangle meshes')
    mesh = trimesh.util.concatenate(meshes)
    if not np.isfinite(mesh.vertices).all() or len(mesh.faces)==0:
        raise ValueError('empty or non-finite geometry')
    raw_watertight = bool(mesh.is_watertight)
    geom = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
    audit = dict(id=rid, path=record['path'], size_xyz_mm=(geom.extents*1000).round(2).tolist(),
                 bounds_m=geom.bounds.tolist(), faces=int(len(geom.faces)), parts=len(meshes),
                 raw_watertight=raw_watertight, welded_watertight=bool(geom.is_watertight),
                 winding_consistent=bool(geom.is_winding_consistent),
                 note='Vertex welding is topology-only; no physical validity established.')
    if rid in SOFT:
        # Rough solid candidate, matching the existing bread pipeline's voxel fill approach.
        # Preserve the visual frame after marching cubes (the helper centers its output).
        from risk_mvp.soft_grasp import voxel_resurface
        import tetgen
        original_center = geom.bounds.mean(axis=0)
        if len(geom.faces)>30000:
            geom = geom.simplify_quadric_decimation(face_count=30000)
        repaired = voxel_resurface(geom, .004)
        repaired.apply_translation(original_center)
        repaired.export(dst/'fem_candidate_surface.obj')
        audit['candidate_surface_watertight'] = bool(repaired.is_watertight)
        audit['candidate_surface_faces'] = int(len(repaired.faces))
        audit['candidate'] = str((dst/'fem_candidate_surface.obj').relative_to(ROOT))
        audit['candidate_type'] = 'voxel-filled solid FEM surface; loses holes and internal structure'
        tet = tetgen.TetGen(np.asarray(repaired.vertices, dtype=np.float64),
                            np.asarray(repaired.faces, dtype=np.int32))
        verts, elems, *_ = tet.tetrahedralize(switches='pq1.5/5a0.00000005Q')
        v = np.asarray(verts); t = np.asarray(elems, dtype=np.int64)
        if len(t)==0 or t.shape[1]!=4:
            raise ValueError('TetGen generated no linear tetrahedra')
        signed6 = np.linalg.det(np.stack([v[t[:,1]]-v[t[:,0]], v[t[:,2]]-v[t[:,0]], v[t[:,3]]-v[t[:,0]]], axis=1))
        t[signed6<0] = t[signed6<0][:,[0,2,1,3]]
        volumes = np.abs(signed6)/6
        if not np.isfinite(volumes).all() or (volumes <= 1e-18).any():
            raise ValueError('degenerate tetrahedra')
        np.savez_compressed(dst/'fem_candidate_tets.npz', vertices_m=v, tetrahedra=t)
        write_msh(dst/'fem_candidate_tets.msh', v, t)
        audit.update(tetrahedra=int(len(t)), tet_vertices=int(len(v)),
                     min_tet_volume_m3=float(volumes.min()), total_tet_volume_m3=float(volumes.sum()),
                     tets=str((dst/'fem_candidate_tets.msh').relative_to(ROOT)))
    elif rid in HOLLOW:
        geom.export(dst/'nonconvex_surface_candidate.obj')
        audit['candidate'] = str((dst/'nonconvex_surface_candidate.obj').relative_to(ROOT))
        audit['candidate_type'] = 'nonconvex surface only; cavity preserved; dynamic solver compatibility unverified'
    else:
        hull = geom.convex_hull
        hull.export(dst/'convex_hull_candidate.obj')
        audit['candidate'] = str((dst/'convex_hull_candidate.obj').relative_to(ROOT))
        audit['candidate_type'] = 'single convex hull; approximate, removes concavities; contact fidelity unverified'
        audit['candidate_faces'] = int(len(hull.faces))
    (dst/'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')

def main():
    if len(sys.argv)>1:
        rr = next(x for x in records() if x['id']==sys.argv[1])
        work(rr)
        return
    all_results=[]
    env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for r in records():
        out = OUT/'meshes'/r['id']
        out.mkdir(parents=True, exist_ok=True)
        try:
            p = subprocess.run([sys.executable, __file__, r['id']], cwd=ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
            (out/'prepare.log').write_text(p.stdout, errors='replace')
            a = json.loads((out/'audit.json').read_text()) if p.returncode == 0 else dict(id=r['id'], error='preparation failed', exit_code=p.returncode)
        except subprocess.TimeoutExpired as e:
            output = (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
            (out/'prepare.log').write_text(output+'\nTIMEOUT after 180 seconds\n')
            a = dict(id=r['id'], error='timeout')
        all_results.append(a)
        print(r['id'], a.get('candidate_type', a.get('error')), flush=True)
    (OUT/'mesh_audit.json').write_text(json.dumps(all_results, ensure_ascii=False, indent=2)+'\n')

if __name__ == '__main__':
    main()
