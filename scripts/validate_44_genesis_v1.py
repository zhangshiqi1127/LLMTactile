#!/usr/bin/env python3
"""Isolated Genesis drop/settle audit for the frozen 44-object snapshot.

No runtime configuration is modified. FEM uses the archived tetrahedra and a
process-local loader; rigid models use their stored collision geometries.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / 'risk_mvp/assets/dataset_44_snapshot_v1'
OUT = ROOT / 'outputs/risk_mvp/dataset44_genesis_validation_v1'
MANIFEST = json.loads((SNAP / 'manifest.json').read_text())


def asset_path(value):
    """Resolve snapshot-relative paths and separately archived adaptations."""
    p = Path(value)
    if p.is_absolute():
        return p
    candidate = SNAP / p
    return candidate if candidate.exists() else ROOT / p


def worker(oid, backend, dt, duration, model, press_mm, newton_iters, linesearch_iters,
           drop_mm, floor_height, gravity, sample_steps, split_precision, floor_contact_type, hydro_stiffness, rotate_x):
    import numpy as np
    import genesis as gs
    from scipy.spatial import cKDTree

    item = next(x for x in MANIFEST['objects'] if x['id'] == oid)
    par = item['parameters']
    soft = item['representation'] == 'deformable_candidate'
    data = {'id': oid, 'name': item['name'], 'group': item['group'], 'representation': item['representation'],
            'backend': backend, 'dt_s': dt, 'duration_s': duration, 'status': 'running',
            'drop_mm': drop_mm, 'floor_height_m': floor_height, 'gravity_m_s2': gravity,
            'note': '独立重力落地/静置试验；不含手、抓取、XHand 摩擦或损伤模型。'}
    if press_mm > 0:
        if not soft:
            raise ValueError('prescribed-displacement probe is only defined for soft objects')
        data['note'] = '独立节点位移加载：固定底部、顶部缓慢压下，不含手、接触力或损伤模型。'
    dest = OUT / oid
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / 'result.json'
    t0 = time.time()
    try:
        gs.init(backend=getattr(gs, backend), precision='64', logging_level='warning')
        opts = dict(sim_options=gs.options.SimOptions(dt=dt, substeps=1, gravity=(0, 0, -gravity)), show_viewer=False)
        if soft:
            opts.update(fem_options=gs.options.FEMOptions(use_implicit_solver=True, floor_height=floor_height,
                        damping_alpha=.5, damping_beta=.0005, enable_vertex_constraints=press_mm > 0,
                        n_newton_iterations=newton_iters, n_linesearch_iterations=linesearch_iters),
                        coupler_options=gs.options.SAPCouplerOptions(rigid_floor_contact_type='none', rigid_rigid_contact_type='none', fem_floor_contact_type=floor_contact_type, hydroelastic_stiffness=hydro_stiffness))
        scene = gs.Scene(**opts)
        if not soft:
            scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=.8))
        g = item['geometry_source_record']
        mu = par['reference_friction']['value']
        if soft:
            import genesis.utils.element as eu
            if split_precision == 'float64':
                # Match Genesis' surface-tet splitting while avoiding the original
                # float32 centroid rounding. Diagnostic process-local override only.
                import igl
                def split_precise(v, e):
                    faces, *_ = igl.boundary_facets(e)
                    surface_nodes = np.zeros(len(v), dtype=bool)
                    surface_nodes[faces.reshape(-1)] = True
                    split = np.all(surface_nodes[e], axis=1)
                    if not np.any(split):
                        return v, e
                    selected = e[split]
                    centers = np.mean(v[selected], axis=1, dtype=np.float64)
                    idx = np.arange(len(v), len(v)+len(selected), dtype=np.int32)
                    a,b,c,d = selected.T
                    new = np.stack([np.stack([a,b,c,idx], axis=1), np.stack([a,b,idx,d], axis=1),
                                    np.stack([a,idx,c,d], axis=1), np.stack([idx,b,c,d], axis=1)], axis=1).reshape(-1,4)
                    return np.concatenate([v, centers]), np.concatenate([e[~split], new])
                eu.split_all_surface_tets = split_precise
            tetfile = asset_path(item['tetrahedral_candidate_path'])
            stored = np.load(tetfile)
            verts = np.asarray(stored['vertices_m'], dtype=float)
            tets = np.asarray(stored['tetrahedra'], dtype=np.int32)
            path = asset_path(g.get('surface_obj') or g['path'])
            data['asset_path'] = os.path.relpath(path, SNAP)
            data['tetrahedral_candidate_path'] = os.path.relpath(tetfile, SNAP)
            data['stored_tetrahedra'] = len(tets)
            data['physics_parameters'] = {'young_modulus_kPa': par['young_modulus_kPa']['value'],
                'poisson_ratio': par['poisson_ratio']['value'], 'density_kg_m3': par['density_kg_m3']['value'],
                'reference_friction': mu, 'mass_g_reference': par['mass_g']['value'],
                'friction_note': '源系数仅作为诊断候选；地面摩擦不是 XHand 接触标定。'}

            def archived_elements(mesh, **kwargs):
                # Genesis requires welded surface vertices first. Reorder the stored
                # tet nodes by coordinate and remap element indices, without remeshing.
                sv = np.asarray(mesh.vertices)
                dist, idx = cKDTree(verts).query(sv)
                if np.max(dist) > 1e-6 or len(set(idx.tolist())) != len(idx):
                    raise ValueError(f'archived tet and welded surface do not match: max={max(dist):g}')
                remainder = np.setdiff1d(np.arange(len(verts)), idx, assume_unique=True)
                order = np.concatenate([idx, remainder])
                inverse = np.empty(len(order), dtype=np.int32)
                inverse[order] = np.arange(len(order), dtype=np.int32)
                data['surface_mapping_max_error_m'] = float(np.max(dist))
                return verts[order].copy(), inverse[tets]

            eu.mesh_to_elements = archived_elements
            from scipy.spatial.transform import Rotation
            rot = Rotation.from_euler('xyz', [rotate_x, 0, 0], degrees=True).as_matrix()
            rotated = (verts - verts.mean(axis=0)) @ rot.T + verts.mean(axis=0)
            bottom = float(rotated[:, 2].min())
            morph = gs.morphs.Mesh(file=str(path), pos=(0, 0, drop_mm*.001 - bottom), euler=(rotate_x, 0, 0), decimate=False)
            data['physics_parameters']['initial_rotation_x_deg'] = rotate_x
            mat = gs.materials.FEM.Elastic(E=par['young_modulus_kPa']['value'] * 1000.,
                nu=par['poisson_ratio']['value'], rho=par['density_kg_m3']['value'],
                model=model, friction_mu=mu)
            data['physics_parameters']['constitutive_model'] = model
            data['physics_parameters']['newton_iterations'] = newton_iters
            data['physics_parameters']['linesearch_iterations'] = linesearch_iters
            data['physics_parameters']['surface_tet_split_centroid_precision'] = split_precision
            data['physics_parameters']['fem_floor_contact_type'] = floor_contact_type
            data['physics_parameters']['hydroelastic_stiffness'] = hydro_stiffness
            entity = scene.add_entity(morph, material=mat)
        else:
            path = asset_path(g['path'])
            data['asset_path'] = os.path.relpath(path, SNAP)
            ext = path.suffix.lower()
            cls = {'.xml': gs.morphs.MJCF, '.usd': gs.morphs.USD, '.obj': gs.morphs.Mesh}[ext]
            kwargs = {'file': str(path), 'pos': (0, 0, .25)}
            if ext == '.obj':
                # Convex hull is diagnostic; it can close holes and must not be
                # interpreted as a validated collision representation.
                kwargs.update(convexify=True, decompose_object_error_threshold=float('inf'))
                data['geometry_warning'] = 'OBJ 的本轮刚体碰撞使用凸包近似，可能封闭空腔。'
            morph = cls(**kwargs)
            entity = scene.add_entity(morph, material=gs.materials.Rigid(friction=mu))
            data['physics_parameters'] = {'mass_g_reference': par['mass_g']['value'], 'reference_friction': mu,
                'friction_note': '直接将源参考系数用于本轮地面诊断，不代表 XHand 的等效摩擦。'}
        data['add_entity_ok'] = True
        scene.build()
        data['scene_build_ok'] = True
        as_np = lambda x: x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)
        if soft:
            ref = as_np(entity.get_state().pos).reshape(-1, 3)
            el = as_np(entity.get_el2v()).astype(np.int64).reshape(-1, 4)
            def det(v):
                t = v[el]
                return np.einsum('ij,ij->i', np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]), t[:,3]-t[:,0])
            ref_det = det(ref)
            if np.any(abs(ref_det) < 1e-20):
                raise ValueError('near-degenerate FEM reference determinant below 1e-20 m^3; volume-ratio audit aborted')
            data.update(n_vertices=len(ref), n_elements=len(el),
                        effective_mass_g=float(np.sum(abs(ref_det))/6 * par['density_kg_m3']['value'] * 1000),
                        tet_note='使用存档四面体，重新索引并执行 Genesis split_all_surface_tets。')
            if press_mm > 0:
                extent_z = float(np.ptp(ref[:, 2]))
                bottom_ids = np.flatnonzero(ref[:, 2] < ref[:, 2].min() + min(.002, .06 * extent_z))
                top_z = float(ref[:, 2].max())
                peak_xy = ref[np.argmax(ref[:, 2]), :2]
                top_ids = np.flatnonzero((ref[:, 2] > top_z-min(.003, .1 * extent_z)) &
                                          (np.linalg.norm(ref[:, :2]-peak_xy, axis=1) < .015))
                if len(bottom_ids) < 3 or len(top_ids) < 3 or np.intersect1d(bottom_ids, top_ids).size:
                    raise ValueError(f'insufficient distinct constrained vertices: bottom={len(bottom_ids)} top={len(top_ids)}')
                entity.set_vertex_constraints(bottom_ids, target_poss=ref[bottom_ids])
                entity.set_vertex_constraints(top_ids, target_poss=ref[top_ids])
                data['controlled_press'] = {'displacement_mm': press_mm, 'ramp_duration_s': duration/2,
                    'bottom_fixed_nodes': len(bottom_ids), 'top_displaced_nodes': len(top_ids),
                    'note': '固定底部并直接约束上部节点位移，不是手指接触，也不测接触力或损伤。'}
        else:
            source_mass = float(as_np(entity.get_mass()).reshape(-1)[0])
            data['loaded_mass_g'] = 1000 * source_mass
            entity.set_mass(par['mass_g']['value'] / 1000.)
            data['applied_mass_g'] = float(as_np(entity.get_mass()).reshape(-1)[0]) * 1000
            data['n_links'] = entity.n_links
            data['n_collision_geoms'] = entity.n_geoms
            # Normalize the initial collision AABB to a 2 mm drop.
            bounds = as_np(entity.get_AABB()).reshape(2, 3)
            pos = as_np(entity.get_pos()).reshape(3)
            pos[2] += drop_mm*.001 - bounds[0,2]
            entity.set_pos(pos, zero_velocity=True)
            data['initial_collision_extent_mm'] = ((bounds[1]-bounds[0])*1000).tolist()
        steps = round(duration / dt)
        every = sample_steps if sample_steps else max(1, round(.05 / dt))
        samples = []
        for step in range(steps + 1):
            if step % every == 0 or step == steps:
                if soft:
                    p = as_np(entity.get_state().pos).reshape(-1, 3)
                    if not np.isfinite(p).all():
                        samples.append({'step': step, 'finite': False})
                        break
                    rat = det(p) / ref_det
                    worst = int(np.argmin(rat))
                    bad_indices = np.flatnonzero(rat <= 0)
                    samples.append({'step': step, 'finite': bool(np.isfinite(rat).all()),
                        'min_z_m': float(p[:,2].min()), 'max_z_m': float(p[:,2].max()),
                        'center_m': p.mean(axis=0).tolist(), 'min_volume_ratio': float(rat.min()),
                        'inverted': int(len(bad_indices)), 'near_collapse': int(np.count_nonzero(rat < .1)),
                        'worst_tet_index': worst, 'worst_tet_rest_volume_m3': float(abs(ref_det[worst])/6),
                        'inverted_sample_tet_indices': bad_indices[:10].tolist(),
                        'worst_tet_normalized_rest_center': ((ref[el[worst]].mean(axis=0)-ref.min(axis=0))/np.maximum(np.ptp(ref,axis=0),1e-12)).tolist()})
                else:
                    p = as_np(entity.get_pos()).reshape(3)
                    q = as_np(entity.get_quat()).reshape(4)
                    vel = as_np(entity.get_vel()).reshape(3)
                    aabb = as_np(entity.get_AABB()).reshape(2, 3)
                    finite = bool(np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(vel).all() and np.isfinite(aabb).all())
                    samples.append({'step': step, 'finite': finite, 'position_m': p.tolist(),
                        'velocity_m_s': vel.tolist(), 'min_z_m': float(aabb[0,2]), 'max_z_m': float(aabb[1,2])})
                    if not finite: break
            if step < steps:
                if soft and press_mm > 0:
                    target = ref[top_ids].copy()
                    target[:, 2] -= press_mm * .001 * min(1., (step + 1) / max(1, steps/2))
                    entity.update_constraint_targets(top_ids, target)
                scene.step()
        data['samples'] = samples
        data['finite'] = all(x['finite'] for x in samples)
        data['completed_steps'] = samples[-1]['step']
        data['min_z_m'] = min(x.get('min_z_m', 1.) for x in samples)
        data['final_z_m'] = samples[-1].get('min_z_m')
        if soft:
            data['min_volume_ratio'] = min(x.get('min_volume_ratio', 1.) for x in samples)
            data['max_inverted'] = max(x.get('inverted', 0) for x in samples)
            data['max_near_collapse'] = max(x.get('near_collapse', 0) for x in samples)
        moved = True if soft else abs(samples[-1]['min_z_m'] - samples[0]['min_z_m']) > .0005
        data['drop_motion_observed'] = bool(moved)
        data['status'] = 'pass' if data['finite'] and data['completed_steps'] == steps and data['min_z_m'] > -.01 and (not soft or (data['max_inverted'] == 0 and data['max_near_collapse'] == 0)) and moved else 'dynamic_warning'
    except BaseException as exc:
        data['status'] = 'error'
        data['error'] = f'{type(exc).__name__}: {exc}'
        data['traceback'] = traceback.format_exc()
    finally:
        data['elapsed_s'] = time.time() - t0
        output.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=True) + '\n')
        print('RESULT', oid, data['status'], data.get('error',''), flush=True)


def main():
    global OUT, MANIFEST
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker')
    ap.add_argument('--backend', choices=['cpu', 'gpu'], default='gpu')
    ap.add_argument('--dt', type=float, default=.005)
    ap.add_argument('--duration', type=float, default=1.)
    ap.add_argument('--model', choices=['linear_corotated', 'stable_neohookean'], default='linear_corotated')
    ap.add_argument('--press-mm', type=float, default=0., help='Diagnostic soft vertex displacement; 0 runs drop/settle.')
    ap.add_argument('--newton-iters', type=int, default=1)
    ap.add_argument('--linesearch-iters', type=int, default=0)
    ap.add_argument('--drop-mm', type=float, default=2.)
    ap.add_argument('--floor-height', type=float, default=0.)
    ap.add_argument('--gravity', type=float, default=9.81)
    ap.add_argument('--sample-steps', type=int, default=0, help='0 samples every 50 ms; 1 samples every physics step.')
    ap.add_argument('--split-precision', choices=['source', 'float64'], default='source')
    ap.add_argument('--floor-contact-type', choices=['tet', 'vert'], default='tet')
    ap.add_argument('--hydro-stiffness', type=float, default=1e8)
    ap.add_argument('--rotate-x', type=float, default=0.)
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--timeout', type=int, default=300)
    ap.add_argument('--out', type=Path, default=OUT, help='Independent output directory; defaults to the first audit.')
    ap.add_argument('--manifest', type=Path, default=SNAP/'manifest.json', help='Independent manifest for diagnostic alternatives.')
    args = ap.parse_args()
    OUT = args.out.resolve()
    MANIFEST = json.loads(args.manifest.read_text())
    if args.worker:
        worker(args.worker, args.backend, args.dt, args.duration, args.model, args.press_mm, args.newton_iters, args.linesearch_iters,
               args.drop_mm, args.floor_height, args.gravity, args.sample_steps, args.split_precision, args.floor_contact_type, args.hydro_stiffness, args.rotate_x)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', TI_NUM_THREADS='2')
    selected = [x for x in MANIFEST['objects'] if not args.ids or x['id'] in args.ids]
    for item in selected:
        oid = item['id']
        folder = OUT / oid
        folder.mkdir(parents=True, exist_ok=True)
        # A failed rerun must never be mistaken for an older successful result.
        (folder/'result.json').unlink(missing_ok=True)
        print('START', oid, item['name'], flush=True)
        cmd = [sys.executable, __file__, '--worker', oid, '--backend', args.backend,
               '--dt', str(args.dt), '--duration', str(args.duration), '--out', str(OUT), '--manifest', str(args.manifest.resolve()), '--model', args.model, '--press-mm', str(args.press_mm), '--newton-iters', str(args.newton_iters), '--linesearch-iters', str(args.linesearch_iters), '--drop-mm', str(args.drop_mm), '--floor-height', str(args.floor_height), '--gravity', str(args.gravity), '--sample-steps', str(args.sample_steps), '--split-precision', args.split_precision, '--floor-contact-type', args.floor_contact_type, '--hydro-stiffness', str(args.hydro_stiffness), '--rotate-x', str(args.rotate_x)]
        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=args.timeout)
            (folder/'worker.log').write_text(proc.stdout, errors='replace')
            if not (folder/'result.json').exists():
                (folder/'result.json').write_text(json.dumps({'id': oid, 'status': 'process_error', 'returncode': proc.returncode}))
        except subprocess.TimeoutExpired as exc:
            text = exc.stdout or b''
            (folder/'worker.log').write_bytes(text if isinstance(text, bytes) else text.encode())
            (folder/'result.json').write_text(json.dumps({'id': oid, 'status': 'timeout', 'timeout_s': args.timeout}))
        result = json.loads((folder/'result.json').read_text())
        print('DONE', oid, result['status'], result.get('error', ''), flush=True)


if __name__ == '__main__':
    main()
