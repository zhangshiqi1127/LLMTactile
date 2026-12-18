#!/usr/bin/env python3
"""Isolated rigid pregrasp grid and force scan under reviewed v8 parameters.

The hand starts open, approaches from the stored pose neighborhood and closes;
this is not a historical trajectory replay. Per-finger sustained force is only
a proxy for damage, since two fingers can act on the same object region.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_mvp.pregrasp_search import TEMPLATE, run_episode
from risk_mvp.scene import GraspScene
from scripts.dataset48_parameter_guard import install_post_reset_guard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--id', required=True)
    ap.add_argument('--forces', type=float, nargs='+', required=True,
                    help='index and middle target in N; thumb target is twice this')
    ap.add_argument('--grid-mm', type=float, default=5.)
    ap.add_argument('--center-mm', type=float, nargs=3, default=None,
                    help='optional grid center in mm; default uses the legacy snapshot offset')
    ap.add_argument('--mu-override', type=float, default=None,
                    help='counterfactual diagnostic only; does not change the candidate')
    ap.add_argument('--nonconvex', action='store_true',
                    help='force decomposition of the new nonconvex surface into multiple convex collision parts')
    ap.add_argument('--compound-urdf', type=Path, default=None,
                    help='isolated single-link, multi-collision fixed assembly candidate')
    ap.add_argument('--yaw-deg', type=float, default=0., help='rotate the palm and approach about world vertical')
    ap.add_argument('--audit-only', action='store_true', help='export compound collision pieces and exit before grasp')
    ap.add_argument('--compound-detail', action='store_true', help='request finer compound convex decomposition')
    ap.add_argument('--coacd-threshold', type=float, default=.03, help='convex decomposition quality when --compound-detail is set')
    ap.add_argument('--decimate-faces', type=int, default=3000, help='mesh simplification target for --compound-detail')
    ap.add_argument('--compound-raw', action='store_true', help='diagnostic: preserve original nonconvex collision meshes')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--backend', default='gpu')
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    obj = next(o for o in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects'] if o['id'] == args.id)
    snap_path=ROOT/'outputs/risk_mvp/snapshots'/f'{args.id}.json'
    snap=json.loads(snap_path.read_text()) if snap_path.exists() else None
    if snap is None:
        # Process-local asset adapter; never register or modify the old catalog.
        from risk_mvp import objects as objects_module
        mesh_path=(args.compound_urdf.parent/'assembly_hull.obj').resolve() if args.compound_urdf else ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes'/args.id/('nonconvex_surface_candidate.obj' if args.nonconvex else 'convex_hull_candidate.obj')
        if not mesh_path.exists():
            raise ValueError(f'{args.id}: required preflight mesh is missing: {mesh_path}')
        mesh=trimesh.load(mesh_path,force='mesh',process=False)
        if not isinstance(mesh,trimesh.Trimesh) or len(mesh.vertices)==0:
            raise ValueError(f'invalid isolated collision mesh: {mesh_path}')
        mid=mesh.bounds.mean(axis=0);mesh.apply_translation(-mid)
        actual=mesh.extents*1000
        if not np.allclose(actual,obj['bbox_mm'],rtol=.01,atol=.1):
            raise ValueError(f'collision bbox mismatch: {actual} vs {obj["bbox_mm"]}')
        original_load=objects_module.load
        def isolated_load(oid,*a,**kw):
            if oid!=args.id:return original_load(oid,*a,**kw)
            return dict(id=oid,path=str(mesh_path),mesh=mesh,offset=(-mid).tolist(),
                        extent_m=mesh.extents.tolist(),mass_kg=obj['mass_g']['value']/1000)
        objects_module.load=isolated_load
    center = (np.asarray(snap['offset_m'],float) if snap else np.zeros(3)) if args.center_mm is None else np.asarray(args.center_mm)/1000
    d = args.grid_mm / 1000
    offsets = np.array([center + [dx, 0., dz] for dx in (-d, 0., d) for dz in (-d, 0., d)])
    mass = obj['mass_g']['value']/1000
    mu = obj['friction_mu']['value'] if args.mu_override is None else args.mu_override
    lo, hi = obj['damage']['scenario_force_N']
    if args.compound_urdf:
        if snap is not None or args.nonconvex: raise ValueError('compound applies only to new objects, without --nonconvex')
        import genesis as gs
        from genesis.engine.entities.rigid_entity.description import KinematicEntityDescription
        original_add = gs.Scene.add_entity
        original_resolve = KinematicEntityDescription._resolve_geoms
        swap_count = [0]
        def compound_add(self, morph, *a, **kw):
            if isinstance(morph, gs.morphs.Mesh) and str(morph.file) == str(mesh_path):
                options = {'coacd_options': gs.options.CoacdOptions(threshold=args.coacd_threshold), 'decimate_face_num': args.decimate_faces} if args.compound_detail else {}
                if args.compound_raw:
                    options.update(decimate=False, watertighten=0)
                morph = gs.morphs.URDF(file=str(args.compound_urdf.resolve()), pos=morph.pos,
                                       fixed=False, convexify=not args.compound_raw, decompose_object_error_threshold=0., **options)
                swap_count[0] += 1
            return original_add(self, morph, *a, **kw)
        def separate_parts(self, morph, infos, is_robot):
            if str(getattr(morph, 'file', '')) == str(args.compound_urdf.resolve()):
                collisions = [g for g in infos if g['contype'] or g['conaffinity']]
                if len(collisions) != 2: raise RuntimeError(f'expected two source collision meshes, got {len(collisions)}')
                # Genesis groups equal post-processing options and otherwise merges
                # concave meshes. Distinct near-zero thresholds keep each source
                # part in its own decomposition group without altering the asset.
                for i, info in enumerate(collisions):
                    info['decompose_error_threshold'] = i * 1e-8
            return original_resolve(self, morph, infos, is_robot)
        gs.Scene.add_entity = compound_add
        KinematicEntityDescription._resolve_geoms = separate_parts
        try: sc = GraspScene(args.id, len(offsets), backend=args.backend)
        finally:
            gs.Scene.add_entity = original_add
            KinematicEntityDescription._resolve_geoms = original_resolve
        if swap_count[0] != 1 or len(sc.obj.base_link.geoms) < 2:
            raise RuntimeError(f'compound import failed: swaps={swap_count[0]}, links={[(x.name,len(x.geoms)) for x in sc.obj.links]}, base collision geoms={len(sc.obj.base_link.geoms)}')
    elif args.nonconvex:
        if snap is not None:raise ValueError('--nonconvex is available only for expansion assets')
        import genesis as gs
        original_mesh_init=gs.morphs.Mesh.__init__
        def decomposed_init(self,*a,**kw):
            if str(kw.get('file'))==str(mesh_path):kw['decompose_object_error_threshold']=0.
            return original_mesh_init(self,*a,**kw)
        gs.morphs.Mesh.__init__=decomposed_init
        try:sc=GraspScene(args.id,len(offsets),backend=args.backend)
        finally:gs.morphs.Mesh.__init__=original_mesh_init
    else:
        sc = GraspScene(args.id, len(offsets), backend=args.backend)
    if args.audit_only:
        if not args.compound_urdf: raise ValueError('--audit-only requires --compound-urdf')
        points = np.array([[0.,0.,z] for z in np.linspace(mesh.bounds[0,2],mesh.bounds[1,2],7)[1:-1]])
        points_world = points + sc.center0
        occupied = np.zeros(len(points),dtype=bool)
        part_info=[]
        for i,g in enumerate(sc.obj.base_link.geoms):
            vertices=np.asarray(g.get_verts().detach().cpu()).reshape(sc.E,-1,3)[0]
            part=trimesh.Trimesh(vertices=vertices,faces=np.asarray(g.mesh.trimesh.faces),process=False)
            part.export(args.out/f'collision_part_{i:03d}.obj')
            occupied |= part.contains(points_world)
            part_info.append({'vertices':len(vertices),'faces':len(part.faces),'bounds_m':part.bounds.tolist()})
        (args.out/'collision_audit.json').write_text(json.dumps({'source':str(args.compound_urdf),
            'count':len(part_info),'parts':part_info,'probe_local_m':points.tolist(),
            'inside_any_convex_part':occupied.tolist(),
            'note':'five axis probes only; cannot validate all cavity walls or deformations'},indent=2)+'\n')
        print('collision audit',args.id,'parts',len(part_info),'center occupied',occupied.tolist(),flush=True)
        return
    # run_episode uses reset(), rather than restore(); hook the same post-reset
    # guard without modifying the shared GraspScene implementation.
    old_reset = sc.reset
    sc.restore = lambda _unused: old_reset()
    audit = install_post_reset_guard(sc, np.full(sc.E, mass), np.full(sc.E, mu))
    sc.reset = lambda: sc.restore(None)
    spec = json.loads(TEMPLATE.read_text())
    if args.yaw_deg:
        from scipy.spatial.transform import Rotation
        from risk_mvp.pregrasp_search import TEMPLATE_HALF_X
        rot = Rotation.from_euler('z', args.yaw_deg, degrees=True)
        w, x, y, z = spec['palm_quaternion_wxyz']
        x, y, z, w = (rot * Rotation.from_quat([x, y, z, w])).as_quat()
        spec['palm_quaternion_wxyz'] = [w, x, y, z]
        shift = np.array([sc.info['extent_m'][0]/2 - TEMPLATE_HALF_X, 0., 0.])
        spec['palm_offset_m'] = (rot.apply(np.asarray(spec['palm_offset_m'])+shift)-shift).tolist()
    all_rows = []
    for force in args.forces:
        rows, log, meta = run_episode(sc, spec, offsets,
                                      targets={'thumb':2*force,'index':force,'middle':force})
        phase = np.asarray(log['phase'])
        fn = np.stack([np.asarray(log[f]) for f in ('thumb','index','middle')], axis=2)
        np.savez_compressed(args.out/f'trace_{force:g}.npz', phase=phase, fn=fn)
        active = fn[phase != 'settle']
        sustained = np.minimum(np.minimum(active[:-2], active[1:-1]), active[2:]).max(axis=0)
        for row, s in zip(rows, sustained):
            row.update(target_index_middle_N=force, target_thumb_N=2*force,
                       peak_sustained_finger_N=float(s.max()),
                       sum_sustained_finger_peaks_N=float(s.sum()),
                       sum_finger_proxy_low_crossed=bool(s.sum()>=lo),
                       finger_proxy_low_crossed=bool(np.max(s)>=lo),
                       finger_proxy_mid_crossed=bool(np.max(s)>=(lo+hi)/2),
                       finger_proxy_high_crossed=bool(np.max(s)>=hi))
        all_rows.extend(rows)
        print(json.dumps({'object':args.id,'target_N':force,'held':sum(r['success'] for r in rows),
                          'sum_finger_proxy_below_low':sum(r['success'] and not r['sum_finger_proxy_low_crossed'] for r in rows)},ensure_ascii=False), flush=True)
    out = {'object':args.id,'name':obj['name'],'mass_g':mass*1000,'mu':mu,
           'damage_interval_N':[lo,hi],'grid_center_m':center.tolist(),
           'mu_source':'v8 candidate' if args.mu_override is None else 'counterfactual override; v8 not changed',
           'mesh_source':'legacy object mesh' if snap else str(mesh_path.relative_to(ROOT)),
           'mesh_note':('fixed lid/body compound assembly, geometry and inertia approximate' if args.compound_urdf else 'forced multi-convex decomposition; cavity and inertia need validation' if args.nonconvex else 'Genesis convexified contact; concavities and thin walls are approximated'),
           'compound_urdf':str(args.compound_urdf) if args.compound_urdf else None,
           'compound_raw_nonconvex':bool(args.compound_raw),
           'palm_yaw_deg':args.yaw_deg,
           'collision_geom_count':len(sc.obj.base_link.geoms),
           'grid_mm':args.grid_mm,'reset_audit':audit,'rows':all_rows,
           'limitations':['one tripod orientation, nine nearby offsets and finitely many force targets',
                          'finger force is not a contact-region sum and may underestimate damage',
                          'three consecutive 60 Hz samples, excludes settle; simulated thresholds are not measured damage',
                          'applies friction to whole robot and object; does not establish real hand force capability']}
    (args.out/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
