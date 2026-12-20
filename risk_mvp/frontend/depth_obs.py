"""PoseCoder's observation from depth images of the two fixed scene cameras (front, left), for the real robot.

The grasp evaluation gives PoseCoder the object's true convex hull plus noise (api.observe). On the real robot only
depth images exist. Here (no segmentation model): the depth of each camera is back-projected into the world frame
with the camera's pose and intrinsics (ur7e_xhand_sim/cameras.py, the calibrated poses, the same as the real cameras),
the table is cut off (points more than ABOVE_M above the table, the table height re-estimated from the points near
it), the rest cropped to a box around the object's nominal place, and the largest connected cluster kept. The cameras
see the object from above and the side only, so its points are extruded down to the table; the convex hull of that is
the observation: centre = the hull's bounding-box centre, points = hull vertices about it (at most api.MAX_POINTS),
height = top - table. One object on the table at a time.

  locate  (simulation) every layout the grasp evaluation would grasp: settle, render the depth of both cameras,
          observation as above -> <out>/estimates.json (+ the depth of the first layouts, <out>/depth/)
  grasp   eval_stages.py run with these observations instead of the hull + noise (its arguments after --)
  real    one real capture -> the observation and agent_AC's plan -> <out>/plan.json, obs.npz, points.png
  sim-capture   a depth locate saved -> a capture directory in the real format (to test real + real_traj.py)
Real capture (directory): <cam>_depth.png (uint16, aligned to the colour image, e.g. RealSense rs.align) for cam in
CAMERAS, and capture.json: {"depth_scale": 0.001} (m per unit); optional "intrinsics": {cam: [[fx,0,cx],[0,fy,cy],
[0,0,1]]} (default: the calibrated colour intrinsics, ur7e_xhand_sim/sources/cameras/rgb_intrinsics_20261208.json).

  python risk_mvp/frontend/x5.py depth -- locate --split train --objects 056_tennis_ball --out $D/est_train
  python risk_mvp/frontend/x5.py depth -- grasp --estimates $D/est_train -- run --policy $POL --split train ...
  python risk_mvp/frontend/depth_obs.py real --capture CAPTURE_DIR --out OUT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'ur7e_xhand_sim'))

from risk_mvp.frontend import harness as H  # noqa: E402

CAMERAS = ('scene_front', 'scene_left')
POLICY = ROOT/'risk_mvp/frontend/policies/agent_AC.py'
ABOVE_M = .006            # points this far above the table belong to the object
TABLE_BAND_M = .02        # points within this of the nominal table height re-estimate it
BOX_XY_M, BOX_TOP_M = .15, .30     # crop: +-15 cm about the nominal object place, up to 30 cm above the table
CLUSTER_M = .012          # neighbour distance of the connected cluster
MIN_POINTS = 30
SETTLE_TICKS = 60
SAVE_DEPTH = 2            # layouts per object whose depth images locate saves


# ---------------------------------------------------------------- geometry (no simulator)
def cam_pose(view: dict):
    """(position, R) of a view: R's columns are the optical axes in the world (OpenCV: x right, y down, z forward)."""
    pos = np.asarray(view['position_m'], float)
    z = np.asarray(view['lookat_m'], float)-pos
    z /= np.linalg.norm(z)
    y = -np.asarray(view['up'], float)
    y = y-z*(y@z)
    y /= np.linalg.norm(y)
    return pos, np.stack([np.cross(y, z), y, z], 1)


def backproject(depth_m, K, pos, R, pixel_centre: float = 0., near: float = .05, far: float = 3.):
    """World points of the valid pixels of a z-depth image (m). pixel_centre: 0.5 for Genesis (it samples pixel
    centres), 0 for RealSense (rs2_deproject_pixel_to_point)."""
    d = np.asarray(depth_m, float)
    v, u = np.nonzero(np.isfinite(d) & (d > near) & (d < far))
    z = d[v, u]
    K = np.asarray(K, float)
    x = z*(u+pixel_centre-K[0, 2])/K[0, 0]
    y = z*(v+pixel_centre-K[1, 2])/K[1, 1]
    return np.stack([x, y, z], 1)@np.asarray(R, float).T+np.asarray(pos, float)


def table_height(points, table_z: float, xy, half: float = BOX_XY_M):
    """Median height of the points within TABLE_BAND_M of the nominal table height in the crop box (the nominal
    height if there are none)."""
    p = points[(np.abs(points[:, 0]-xy[0]) < half) & (np.abs(points[:, 1]-xy[1]) < half)]
    band = p[np.abs(p[:, 2]-table_z) < TABLE_BAND_M]
    return float(np.median(band[:, 2])) if len(band) > 50 else float(table_z)


def crop(points, table_z: float, xy, half: float = BOX_XY_M, top: float = BOX_TOP_M, above: float = ABOVE_M):
    p = np.asarray(points, float)
    keep = (np.abs(p[:, 0]-xy[0]) < half) & (np.abs(p[:, 1]-xy[1]) < half) & (p[:, 2] > table_z+above) & \
           (p[:, 2] < table_z+top)
    return p[keep]


def largest_cluster(points, radius: float = CLUSTER_M):
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if len(points) < 2:
        return points
    pairs = cKDTree(points).query_pairs(radius, output_type='ndarray')
    from scipy.sparse import coo_matrix
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points),)*2)
    _, lab = connected_components(g, directed=False)
    return points[lab == np.bincount(lab).argmax()]


def obs_from_points(points, table_z: float, max_points: int = None, seed: int = 0):
    """Observation (api.observe's fields) from the object's visible points: extruded to the table, convex hull."""
    from scipy.spatial import ConvexHull
    from risk_mvp.frontend import api
    max_points = max_points or api.MAX_POINTS
    p = np.asarray(points, float)
    base = p.copy()
    base[:, 2] = table_z
    allp = np.vstack([p, base])
    hull = allp[ConvexHull(allp).vertices]
    lo, hi = hull.min(0), hull.max(0)
    lo[2] = table_z
    centre = (lo+hi)/2
    if len(hull) > max_points:
        hull = hull[np.sort(np.random.default_rng(seed).choice(len(hull), max_points, replace=False))]
    return dict(center=centre, points=hull-centre, height=float(hi[2]-table_z), attempt=0)


def observe_depth(clouds, table_z: float, xy):
    """clouds: world points of each camera -> (observation or None, info)."""
    p = np.vstack([c for c in clouds if len(c)]) if any(len(c) for c in clouds) else np.zeros((0, 3))
    tz = table_height(p, table_z, xy)
    obj = crop(p, tz, xy)
    n_crop = len(obj)
    obj = largest_cluster(obj) if n_crop else obj
    info = dict(points_total=int(len(p)), table_z_est=tz, table_z_nominal=float(table_z), points_crop=int(n_crop),
                points_object=int(len(obj)))
    if len(obj) < MIN_POINTS:
        return None, info
    o = obs_from_points(obj, tz)
    info.update(extent_mm=(1000*np.ptp(o['points'], 0)).round(1).tolist(), height_mm=round(1000*o['height'], 1))
    return o, info


def views():
    from cameras import load_camera_views
    v = load_camera_views()[0]
    return {c: v[c] for c in CAMERAS}


# ---------------------------------------------------------------- simulation: locate / grasp
def depth_scene(oid, vs: dict, backend: str):
    """GraspScene with one camera per view, each with its calibrated K (set before the scene builds)."""
    import genesis as gs
    from cameras import configure_intrinsics
    from risk_mvp.scene import GraspScene
    real = gs.Scene.add_camera
    order = iter(CAMERAS)

    def add_camera(self, *args, **kw):
        return configure_intrinsics(real(self, *args, **kw), vs[next(order)])
    gs.Scene.add_camera = add_camera
    try:
        res = tuple(vs[CAMERAS[0]]['resolution'])
        assert all(tuple(vs[c]['resolution']) == res for c in CAMERAS)
        return GraspScene(oid, 1, backend=backend, cameras=[dict(offset=(0., 0., .5), fov=vs[c]['fov_y_deg'])
                                                             for c in CAMERAS], cam_res=res)
    finally:
        gs.Scene.add_camera = real


def render_depths(sc, vs: dict):
    out = []
    for cam, c in zip(sc.cams, CAMERAS):
        cam.set_pose(pos=vs[c]['position_m'], lookat=vs[c]['lookat_m'], up=vs[c]['up'])
        d = cam.render(rgb=False, depth=True, force_render=True)[1]
        out.append(np.asarray(d, float).reshape(cam.res[1], cam.res[0]))
    return out


def cmd_locate(a):
    from risk_mvp import objects as O
    from risk_mvp.scene import TABLE_TOP_Z
    vs = views()
    poses = {c: cam_pose(vs[c]) for c in CAMERAS}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'depth').mkdir(exist_ok=True)
    path = a.out/'estimates.json'
    est = json.loads(path.read_text()) if path.exists() else {}
    seed = H.SPLIT_SEED[a.split] if a.seed is None else a.seed
    for oid in a.objects or H.SPLITS[a.split]:
        if oid in est:
            continue
        O.download([oid])
        sc = depth_scene(oid, vs, a.backend)
        support_z = float(TABLE_TOP_Z+(sc.info.get('stand') or {}).get('lift', 0.))
        rows = {}
        for l in H.layouts(oid, a.layouts, seed):
            centre = sc.center0+np.array([*l['shift_xy'], 0.])          # = SimRunner.centers[layout]
            sc.reset(center=centre[None], yaw=np.deg2rad([l['yaw_deg']]))
            sc.step(sc.target, SETTLE_TICKS)
            settled = sc.object_pose()[0][0]
            depths = render_depths(sc, vs)
            clouds = [backproject(d, vs[c]['intrinsics'], *poses[c], pixel_centre=.5) for d, c in zip(depths, CAMERAS)]
            o, info = observe_depth(clouds, support_z, centre[:2])
            if l['layout'] < SAVE_DEPTH:
                np.savez_compressed(a.out/'depth'/f'{oid}_{l["layout"]}.npz', **dict(zip(CAMERAS, depths)))
            rows[str(l['layout'])] = dict(
                layout=l['layout'], nominal_centre=centre.tolist(), settled_centre=settled.tolist(), info=info,
                center=None if o is None else o['center'].tolist(),
                points=None if o is None else o['points'].round(5).tolist(),
                height=None if o is None else o['height'],
                err_mm=None if o is None else float(np.linalg.norm(o['center']-settled)*1e3),
                true_height_mm=round(1000*sc.info['extent_m'][2], 1))
        est[oid] = dict(cameras=list(CAMERAS), seed=seed, layouts=rows)
        errs = [r['err_mm'] for r in rows.values() if r['err_mm'] is not None]
        print(oid, f'observed {len(errs)}/{len(rows)}, centre error mean {np.mean(errs):.1f} mm, '
                   f'max {np.max(errs):.1f} mm' if errs else 'not observed', flush=True)
        path.write_text(json.dumps(est))


def install_depth_obs(est_path):
    """Patch api.observe: the observation of each layout is the depth one (no extra noise; retries see the same
    one). Layouts without one keep the hull + noise and are listed in the returned report."""
    from risk_mvp.frontend import api
    est = json.loads(Path(est_path).read_text())
    table = {}
    for oid, d in est.items():
        for r in d['layouts'].values():
            table[tuple(np.round(r['nominal_centre'], 6))] = (oid, r)
    real = api.observe
    report = dict(depth=0, not_observed=[])

    def observe(true_center, hull_world, rng, attempt=0):
        hit = table.get(tuple(np.round(np.asarray(true_center, float), 6)))
        if hit is None:
            raise KeyError(f'no depth observation for {np.round(true_center, 4)} (locate with the same split / seed / '
                           f'layouts)')
        oid, r = hit
        if r['center'] is None:
            report['not_observed'].append((oid, r['layout']))
            return real(true_center, hull_world, rng, attempt)
        report['depth'] += 1
        return dict(center=np.asarray(r['center'], float), points=np.asarray(r['points'], float),
                    height=float(r['height']), attempt=int(attempt))
    api.observe = observe
    return report


def cmd_grasp(a):
    from risk_mvp.frontend import eval_stages
    report = install_depth_obs(Path(a.estimates)/'estimates.json')
    sys.argv = ['eval_stages.py']+a.rest
    eval_stages.main()
    out = Path(a.rest[a.rest.index('--out')+1])
    (out/'depth_report.json').write_text(json.dumps(report))
    print('depth observations', report['depth'], 'not observed', len(report['not_observed']), flush=True)


# ---------------------------------------------------------------- real capture -> plan
def mask_directory(root):
    return root/'depth_masks' if (root/'depth_masks').is_dir() else root/'sam'


def read_capture(d: Path, vs: dict):
    from PIL import Image
    meta = json.loads((d/'capture.json').read_text())
    scale = float(meta['depth_scale'])
    out = {}
    for c in vs:
        raw = np.asarray(Image.open(d/f'{c}_depth.png'))
        if raw.dtype != np.uint16:
            raise SystemExit(f'{d}/{c}_depth.png is {raw.dtype}, not uint16')
        K = np.asarray((meta.get('intrinsics') or {}).get(c, vs[c]['intrinsics']), float)
        if tuple(raw.shape[::-1]) != tuple(vs[c]['resolution']):
            raise SystemExit(f'{c}: depth {raw.shape[::-1]} != colour resolution {vs[c]["resolution"]} (align it)')
        out[c] = (raw.astype(float)*scale, K)
    return out, meta


def save_points_png(path, clouds, obs, xy, table_z):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for c, p in clouds.items():
        p = crop(p, table_z-.05, xy, top=BOX_TOP_M+.05, above=-1)
        ax[0].scatter(p[:, 0], p[:, 1], s=.3, label=c)
        ax[1].scatter(p[:, 0], p[:, 2], s=.3, label=c)
    if obs is not None:
        h = obs['points']+obs['center']
        ax[0].scatter(h[:, 0], h[:, 1], s=4, c='k', label='observation hull')
        ax[1].scatter(h[:, 0], h[:, 2], s=4, c='k')
    ax[0].set(xlabel='x (m)', ylabel='y (m)', title='top view', aspect='equal')
    ax[1].set(xlabel='x (m)', ylabel='z (m)', title='side view', aspect='equal')
    ax[0].legend(markerscale=10, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def cmd_sim_capture(a):
    """A saved simulation depth (locate's depth/<id>_<layout>.npz) as a real capture directory (uint16 mm PNGs,
    capture.json), to run `real` and real_traj.py end to end before the robot. Genesis samples pixel centres and
    `real` assumes RealSense's convention: a half-pixel shift, recorded in capture.json."""
    from PIL import Image
    z = np.load(a.depth)
    a.out.mkdir(parents=True, exist_ok=True)
    for c in CAMERAS:
        d = np.nan_to_num(np.asarray(z[c], float), nan=0., posinf=0., neginf=0.)
        Image.fromarray(np.clip(np.round(d*1000), 0, 65535).astype(np.uint16)).save(a.out/f'{c}_depth.png')
    (a.out/'capture.json').write_text(json.dumps(dict(depth_scale=.001, source=str(a.depth),
                                                      note='simulation depth (pixel-centre sampling)'))+'\n')
    print('wrote', a.out, flush=True)


def sam_clouds(capture, out, imgs, vs, checkpoint, boxes, table):
    """Segment the same object in both aligned RGB-D views before planning."""
    from PIL import Image
    import torch
    from scipy.ndimage import binary_dilation, binary_erosion
    from segment_anything import SamPredictor, sam_model_registry

    model = sam_model_registry['vit_b']()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    predictor = SamPredictor(model.eval().to('cuda' if torch.cuda.is_available() else 'cpu'))
    clouds, diagnostics = {}, {}
    for c, box in zip(vs, np.asarray(boxes).reshape(len(vs), 4)):
        d, K = imgs[c]
        rgb = np.asarray(Image.open(capture/f'{c}_color.png').convert('RGB'))
        x0, y0, x1, y1 = box
        if rgb.shape[:2] != d.shape or not (0 <= x0 < x1 < d.shape[1] and 0 <= y0 < y1 < d.shape[0]):
            raise ValueError(f'{c}: invalid RGB/depth dimensions or box {box}')
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(box=box, multimask_output=False)
        mask = masks[0]
        Image.fromarray(mask).save(out/f'{c}_mask.png')
        overlay = rgb.copy()
        overlay[mask] = .55*rgb[mask]+.45*np.array([0, 220, 255])
        Image.fromarray(overlay).save(out/f'{c}_overlay.png')
        # Exclude depth discontinuities along the silhouette.
        pts = backproject(d*binary_erosion(mask, iterations=2), K, *cam_pose(vs[c]))
        if len(pts) < MIN_POINTS:
            raise SystemExit(f'{c}: too few valid SAM depth points ({len(pts)})')
        clouds[c] = pts
        ring = binary_dilation(mask, iterations=25) & ~binary_dilation(mask, iterations=7)
        local = backproject(d*ring, K, *cam_pose(vs[c]))
        local = local[np.abs(local[:, 2]-table) < .1]
        table_z = float(np.median(local[:, 2])) if len(local) >= MIN_POINTS else None
        diagnostics[c] = dict(box=box.tolist(), score=float(scores[0]), pixels=int(mask.sum()),
                              depth_points=len(pts), median_m=np.median(pts, axis=0).tolist(),
                              surrounding_z_m=table_z)
    xy = np.array([diagnostics[c]['median_m'][:2] for c in vs])
    gap = float(np.linalg.norm(xy[:, None]-xy[None, :], axis=-1).max())
    diagnostics['median_xy_gap_mm'] = gap*1000
    (out/'sam.json').write_text(json.dumps(diagnostics, indent=2)+'\n')
    issues = []
    if gap > .020:
        issues.append(f'XY median gap {gap*1000:.1f} mm')
    for c in vs:
        z = diagnostics[c]['surrounding_z_m']
        if z is None or abs(z-table) > .010:
            issues.append(f'{c} surrounding Z {z} m vs table {table} m')
    return clouds, issues


def cmd_real(a):
    from risk_mvp.frontend import api
    from risk_mvp.scene import OBJECT_XY, TABLE_TOP_Z
    vs = views()
    imgs, meta = read_capture(a.capture, vs)
    xy = np.asarray(a.xy if a.xy else OBJECT_XY, float)
    a.out.mkdir(parents=True, exist_ok=True)
    table = float(TABLE_TOP_Z if a.table_z is None else a.table_z)
    if a.sam_checkpoint or a.sam_boxes:
        if not (a.sam_checkpoint and a.sam_boxes):
            raise SystemExit('SAM requires --sam-checkpoint and --sam-boxes')
        if any((a.out/name).exists() for name in ('plan.json', 'obs.npz')):
            raise SystemExit('Use a fresh SAM output directory to avoid stale plans')
        clouds, issues = sam_clouds(a.capture, a.out, imgs, vs, a.sam_checkpoint, a.sam_boxes, table)
        # Visible surface medians are a coarse disagreement check, not a calibration.
        if issues:
            save_points_png(a.out/'points.png', clouds, None, xy, table)
            raise SystemExit('Check registration before planning: ' + ', '.join(issues))
    else:
        clouds = {c: backproject(d, K, *cam_pose(vs[c]), pixel_centre=0.) for c, (d, K) in imgs.items()}
    o, info = observe_depth(list(clouds.values()), table, xy)
    save_points_png(a.out/'points.png', clouds, o, xy, info['table_z_est'])
    res = dict(capture=str(a.capture), policy=str(a.policy), xy=xy.tolist(), info=info, frame='simulation world '
               '(robot base at z 0.2 m), the same as the camera poses of ur7e_xhand_sim/cameras.py')
    if o is None:
        res['error'] = f'only {info["points_object"]} object points (need {MIN_POINTS})'
    else:
        np.savez_compressed(a.out/'obs.npz', center=o['center'], points=o['points'], height=o['height'])
        p, err = api.validate(H.load_policy(a.policy).plan(o))
        if p is None:
            res['error'] = f'plan rejected: {err}'
        else:
            res['plan'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
            res['wrist_target'] = (o['center']+p['offset']).tolist()
            res['observation'] = dict(center=o['center'].tolist(), height=o['height'])
    (a.out/'plan.json').write_text(json.dumps(res, indent=1)+'\n')
    print(json.dumps({k: res[k] for k in ('info', 'error', 'wrist_target') if k in res}), flush=True)
    if 'error' in res:
        raise SystemExit(res['error'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    lo = sub.add_parser('locate')
    lo.add_argument('--split', choices=list(H.SPLITS), default='train')
    lo.add_argument('--objects', nargs='*')
    lo.add_argument('--layouts', type=int, default=24)
    lo.add_argument('--seed', type=int, default=None)
    lo.add_argument('--out', type=Path, required=True)
    lo.add_argument('--backend', default='gpu')
    g = sub.add_parser('grasp')
    g.add_argument('--estimates', required=True, help='the locate --out directory')
    g.add_argument('rest', nargs=argparse.REMAINDER)
    r = sub.add_parser('real')
    r.add_argument('--capture', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--policy', type=Path, default=POLICY)
    r.add_argument('--sam-checkpoint', type=Path, help='Optional SAM ViT-B checkpoint')
    r.add_argument('--sam-boxes', type=int, nargs=8, help='Front then left RGB boxes, each x0 y0 x1 y1 in pixels')
    r.add_argument('--xy', type=float, nargs=2, default=None, help='nominal object place (default: scene.OBJECT_XY)')
    r.add_argument('--table-z', type=float, default=None, help='nominal table height (default: scene.TABLE_TOP_Z)')
    sc_ = sub.add_parser('sim-capture')
    sc_.add_argument('--depth', type=Path, required=True, help="locate's depth/<id>_<layout>.npz")
    sc_.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'grasp' and a.rest[:1] == ['--']:
        a.rest = a.rest[1:]
    dict(locate=cmd_locate, grasp=cmd_grasp, real=cmd_real, **{'sim-capture': cmd_sim_capture})[a.cmd](a)


if __name__ == '__main__':
    main()
