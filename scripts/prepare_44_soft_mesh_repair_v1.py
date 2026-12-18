#!/usr/bin/env python3
"""Generate isolated simplified FEM collision proxies for diagnosis only."""
import argparse
import json
from pathlib import Path

import numpy as np
import tetgen
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT/'risk_mvp/assets/dataset_44_snapshot_v1'
parser = argparse.ArgumentParser()
parser.add_argument('--ids', nargs='+', default=['012_strawberry', 'new_04'])
parser.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v1')
parser.add_argument('--pitch-mm', type=float, default=1.)
parser.add_argument('--source-override', type=Path, help='Diagnostic other-instance OBJ; requires exactly one id.')
parser.add_argument('--match-base-volume', action='store_true', help='Scale proxy to the original instance volume.')
parser.add_argument('--smooth-iterations', type=int, default=3)
parser.add_argument('--smooth-bottom-fraction', type=float, default=1., help='Smooth only this fraction of the original vertical extent.')
args = parser.parse_args()
OUT = args.out.resolve()
manifest = json.loads((SNAP/'manifest.json').read_text())
OUT.mkdir(parents=True, exist_ok=True)
results = []
for ident in args.ids:
    pitch = args.pitch_mm/1000
    item = next(x for x in manifest['objects'] if x['id'] == ident)
    base_src = SNAP/item['geometry_source_record']['surface_obj']
    if args.source_override and len(args.ids) != 1:
        raise ValueError('--source-override requires exactly one object id')
    src = args.source_override.resolve() if args.source_override else base_src
    mesh = trimesh.load(src, force='mesh', process=True)
    assert mesh.is_watertight and mesh.volume > 0
    desired_volume = trimesh.load(base_src, force='mesh', process=True).volume if args.match_base_volume else mesh.volume
    vox = mesh.voxelized(pitch).fill()
    proxy = vox.marching_cubes
    proxy.apply_transform(vox.transform)
    parts = proxy.split(only_watertight=True)
    proxy = max(parts, key=lambda p: abs(p.volume))
    if proxy.volume < 0:
        proxy.invert()
    original_vertices = proxy.vertices.copy()
    trimesh.smoothing.filter_taubin(proxy, iterations=args.smooth_iterations)
    if args.smooth_bottom_fraction < 1:
        z = original_vertices[:,2]; z0,z1=z.min(),z.max(); height=z1-z0
        cutoff = z0 + height * args.smooth_bottom_fraction
        blend_width = height * .10
        weight = np.clip((cutoff-z)/max(blend_width,1e-12),0,1)
        proxy.vertices = original_vertices + weight[:,None]*(proxy.vertices-original_vertices)
    # Preserve closed topology; equalize total volume, retaining the centroid.
    center = mesh.bounds.mean(axis=0)
    proxy.apply_translation(-center)
    proxy.apply_scale((desired_volume/proxy.volume)**(1/3))
    proxy.apply_translation(center)
    if proxy.volume < 0:
        proxy.invert()
    assert proxy.is_watertight and proxy.volume > 0
    dest = OUT/ident
    dest.mkdir(parents=True, exist_ok=True)
    surface = dest/'proxy_surface.obj'
    proxy.export(surface)
    vertices, elements, *_ = tetgen.TetGen(np.asarray(proxy.vertices, dtype=np.float64),
        np.asarray(proxy.faces, dtype=np.int32)).tetrahedralize(switches='pq1.5/10a0.00000005Q')
    elements = np.asarray(elements)
    vertices = np.asarray(vertices)
    tmp = vertices[elements]
    volumes = np.einsum('ij,ij->i', np.cross(tmp[:,1]-tmp[:,0], tmp[:,2]-tmp[:,0]), tmp[:,3]-tmp[:,0])/6
    assert np.all(volumes > 0)
    tetpath = dest/'proxy_tets.npz'
    np.savez_compressed(tetpath, vertices_m=vertices, tetrahedra=elements)
    np.random.seed(31415)
    a = mesh.sample(10000)
    b = proxy.sample(10000)
    d1 = cKDTree(b).query(a)[0]
    d2 = cKDTree(a).query(b)[0]
    stats = {'id': ident, 'source_surface': str(src.relative_to(ROOT)),
        'method': f'{args.pitch_mm:g} mm filled voxelization, marching cubes, {args.smooth_iterations} Taubin iterations below height fraction {args.smooth_bottom_fraction:g}, volume-matched isotropic scale, TetGen',
        'source_bbox_mm': (mesh.extents*1000).tolist(), 'proxy_bbox_mm': (proxy.extents*1000).tolist(),
        'source_volume_cm3': mesh.volume*1e6, 'target_volume_cm3': desired_volume*1e6, 'proxy_volume_cm3': proxy.volume*1e6,
        'volume_relative_difference': proxy.volume/mesh.volume-1,
        'approx_surface_sample_p95_mm': float(max(np.quantile(d1,.95),np.quantile(d2,.95))*1000),
        'min_tet_volume_m3': float(volumes.min()), 'median_tet_volume_m3': float(np.median(volumes)),
        'tetrahedra': len(elements), 'visual_note': ('不同扫描实例的仿真候选；不能直接沿用旧实例视觉，待查对应原始贴图。' if args.source_override else '仿真表面近似；保留原始视觉资产，不自动替换当前清单。')}
    (dest/'geometry_audit.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n')
    item['geometry_source_record']['surface_obj'] = str(surface.resolve())
    item['tetrahedral_candidate_path'] = str(tetpath.resolve())
    results.append(stats)
    print(ident, 'volume diff', stats['volume_relative_difference'], 'tets', len(elements), flush=True)
(OUT/'diagnostic_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
(OUT/'geometry_audit.json').write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n')
