"""Real AC contact regions -> Astra numerical intervals -> censored posterior -> one static allocation."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

FINGERS = ('thumb', 'index', 'middle')


def contact_views(root):
    """Keep only masked colour, object depth and projection data for later AC contacts."""
    import cv2
    from risk_mvp.frontend import depth_obs as D
    if (root/'contact_views.npz').is_file():
        with np.load(root/'contact_views.npz', allow_pickle=False) as data:
            for i, name in enumerate(data['names']):
                yield (str(name), *(data[f'{i}_{key}'] for key in ('tile','transform','pos','rot','depth','K')))
        return
    capture = root/'capture'
    meta = json.loads((capture/'capture.json').read_text())
    cameras = meta.get('views') or D.views()
    images, _ = D.read_capture(capture, cameras)
    for name, view in cameras.items():
        color = cv2.imread(str(capture/f'{name}_color.png'))
        mask = cv2.imread(str(D.mask_directory(root)/f'{name}_mask.png'), 0)
        if color is None or mask is None or not mask.any():
            raise ValueError(f'Missing RGB or object mask for {name}')
        color[mask == 0] = 245
        x, y, w, h = cv2.boundingRect(mask)
        scale = 300/max(w, h)
        transform = np.array([[scale, 0, 192-scale*(x+w/2)], [0, scale, 192-scale*(y+h/2)]])
        tile = cv2.warpAffine(color, transform, (384, 384), borderValue=(245,)*3)
        pos, rot = D.cam_pose(view)
        depth, K = images[name]
        yield name, tile, transform, pos, rot, np.where(mask, depth, 0).astype(np.float32), K


def save_contact_views(root, out):
    views = list(contact_views(root))
    fields = {f'{i}_{key}': value for i, view in enumerate(views)
              for key, value in zip(('tile','transform','pos','rot','depth','K'), view[1:], strict=True)}
    np.savez_compressed(out/'contact_views.npz', names=[v[0] for v in views], **fields)


def contact_sheet(root, points, path):
    """Project this grasp's contacts onto the masked camera views."""
    import cv2
    tiles, marked = [], []
    for name, tile, transform, pos, rot, depth, K in contact_views(root):
        xyz = (points-pos)@rot
        uvz = xyz@K.T
        dots = []
        tiles.append((name, tile.copy(), dots))
        for i, (u, v) in enumerate(uvz[:, :2]/uvz[:, 2:]):
            px, py = round(u), round(v)
            if not (0 <= px < depth.shape[1] and 0 <= py < depth.shape[0]):
                continue
            visible = depth[py, px] > 0 and abs(depth[py, px]-xyz[i, 2]) < .012
            a, b = np.rint(transform@[u, v, 1]).astype(int)
            dots.append((i, a, b, bool(visible)))
            cv2.circle(tile, (a, b), 12, (0, 0, 0), -1)
            cv2.putText(tile, str(i), (a-7, b+7), cv2.FONT_HERSHEY_SIMPLEX, .6,
                        (0, 255, 0) if visible else (0, 185, 255), 2)
        marked.append(tile)
    if path is not None and not cv2.imwrite(str(path), np.hstack(marked)):
        raise OSError(path)
    return tiles


def region_sheet(tiles, labels, points, obs, path):
    """Grade only the three predicted contact patches, never infer a dense material map."""
    import cv2
    colors = {'fragile': (75, 76, 238), 'normal': (46, 187, 248), 'strong': (142, 203, 52)}
    colors['unknown'] = (193, 187, 180)
    projected = bool(tiles)
    if not tiles:
        # Use the mesh without the original cameras.
        cloud = obs['points']
        for name, axes in [('Top XY', [0, 1]), ('Front XZ', [0, 2]), ('Side YZ', [1, 2])]:
            tile = np.full((384, 384, 3), 245, np.uint8)
            scale = 145 / max(np.abs(cloud[:, axes]).max(), 1e-6)
            def project(x):
                return np.rint(192+x[:, axes]*[scale, -scale]).astype(np.int32)
            cv2.fillConvexPoly(tile, cv2.convexHull(project(cloud)), (214, 211, 205))
            for xy in project(cloud):
                cv2.circle(tile, tuple(xy), 1, (178, 167, 149), -1)
            dots = [(i, a, b, None) for i, (a, b) in enumerate(project(points-obs['center']))]
            tiles.append((name, tile, dots))
    width = 384*len(tiles)
    canvas = np.full((568, width, 3), (35, 28, 22), np.uint8)

    def text(msg, x, y, size=.55, color=(245, 244, 240), weight=1):
        cv2.putText(canvas, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    heading = 'ASTRA   /   '+labels['object']['strength'].upper()
    text(heading, 18, 32, .69, weight=2)
    text('Object   '+labels['object']['strength'].upper(), width-235, 32, .57)
    for col, (name, tile, dots) in enumerate(tiles):
        x = col*384
        canvas[52:436, x:x+384] = tile
        text(name, x+12, 78, .55, (70, 60, 50), 2)
        for i, a, b, visible in dots:
            color = colors[labels['regions'].get(i, {}).get('label', 'unknown')]
            center = (x+int(a), 52+int(b))
            cv2.circle(canvas, center, 16, (28, 26, 23), -1, cv2.LINE_AA)
            cv2.circle(canvas, center, 14, color, 3 if visible is False else -1, cv2.LINE_AA)
            text(str(i), center[0]-6, center[1]+6, .53,
                 (255, 255, 255) if visible is False else (20, 18, 15), 2)
    for i, finger in enumerate(FINGERS):
        region = labels['regions'].get(i, {'label': 'unknown'})
        x = i*width//3+18
        color = colors[region['label']]
        text(f'{i}   {finger.upper()}', x, 469, .57, weight=2)
        lo, hi = region['safe_force_N']
        grade = f"{region['label'].upper()}  {lo:g}-{hi:g} N"
        text(grade, x, 502, .64, color, 2)
    note = 'Hollow rings indicate possible occlusion.' if projected else 'Orthographic projections.'
    text('Predicted contacts only.  '+note, 18, 546, .49, (192, 186, 178))
    if not cv2.imwrite(str(path), canvas):
        raise OSError(path)


def asset_names(source):
    """Resolve the original mesh even when planning from a saved observation."""
    asset = source
    if source.name in ('obs.npz', 'object_world.obj'):
        report = source.parent/'localization.json'
        if report.is_file():
            asset = Path(json.loads(report.read_text()).get('asset') or source)
    names = {asset.stem.casefold().removesuffix('_surface'), asset.parent.name.casefold()}
    return names


def ensemble_worker(payload):
    cmd = [sys.executable, '-m', 'risk_mvp.frontend.real_risk', 'ensemble']
    if os.geteuid() == 0:
        uid = int(os.environ.get('SUDO_UID', 0))
        if not uid:
            raise ValueError('Pickled ensembles require a non-root account')
        cmd = ['sudo', '-n', '-H', '-u', f'#{uid}', '--', *cmd]
    try:
        return json.loads(subprocess.check_output(cmd, input=json.dumps(payload), text=True))
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f'ensemble 推理失败，退出码 {exc.returncode}') from None


def history(path):
    rows = [] if path is None else json.loads(path.read_text())
    for row in rows:
        r, lo, broke = row['region'], row['lower'], row['broke']
        if type(r) is not int or not 0 <= r < 3 or type(broke) is not bool or not np.isfinite(lo) or lo < 0:
            raise ValueError(f'Invalid censor row {row}')
        if broke and not lo < row['upper'] < np.inf:
            raise ValueError(f'Invalid break interval {row}')
    return rows


def posterior(labels, rows, checkpoint, group):
    from risk_mvp.frontend.real_astra import validated
    regions, obj = labels['regions'], labels['object']
    validated(dict(object=obj, regions=[dict(v, id=int(i)) for i,v in regions.items()]))
    k = len(FINGERS)
    if checkpoint is None:
        from risk_mvp import bayes_prior as BP
        mu, _, offsets, _ = BP.prior_params(regions, obj, k)
        info = dict(prior='astra_intervals', prior_source='astra',
                    object_median_N=float(np.exp(mu)),
                    region_factors=dict(zip(FINGERS, np.exp(offsets).tolist())),
                    median_N=BP.median_threshold(regions, obj, k, rows).tolist())
        return BP.hazard(regions, obj, k, rows), info

    import torch
    from risk_mvp import censor_bayes as CB
    from risk_mvp.frontend import e2e
    from risk_mvp.risk_model import TACT_DIM
    # Only local trusted e2e.train-cb checkpoints include the familiarity reference set.
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if 'ensemble' not in ck:
        raise ValueError('Expected e2e.py train-cb ensemble with familiarity data')
    ens = ck['ensemble']
    if ens.gpri.get(e2e.HW_BASE):
        e2e.install_hw_base()
    ens.device = 'cpu'
    ens.nets = [net.cpu().eval() for net in ens.nets]
    rec = dict(vlm=regions, vlm_object=obj, condition='real', variant='real',
               thresholds_N=[None]*k)
    # No simulated settle trajectory is available before touching the real object.
    settle = [(np.zeros((k, TACT_DIM)), {}, {})]
    samples = e2e.cb_samples([rec], 'real', settle, [rows], group=group)
    lp, trust = ens.logpost(samples, k)
    info = dict(prior='ensemble', checkpoint=str(checkpoint), group=group,
                trust=float(trust.item()), settle='zero')
    info['median_N'] = CB.median_of(lp)[0].tolist()
    return e2e.convex_hazard(CB.hazard_on_grid(lp)[0].numpy()), info


def allocate(args, obs, plan):
    from risk_mvp import allocator
    from risk_mvp.frontend import kin, depth_obs as D
    touch = kin.check(obs, plan)['touch']
    if set(touch) != set(FINGERS) or set(plan['forces']) != set(FINGERS):
        raise ValueError(f'Risk allocation requires AC thumb/index/middle contacts, got {list(touch)}')
    points = np.array([touch[f]['point'] for f in FINGERS])
    normals = np.array([touch[f]['normal_in'] for f in FINGERS])
    contacts = allocator.Contacts(points-obs['center'], normals, np.arange(3), FINGERS)
    root = args.source.parent
    out = getattr(args, 'run_dir', None)
    if out is None:
        out = root/'risk'/uuid4().hex[:12]
        try:
            out.mkdir(parents=True)
        except PermissionError:
            out = Path.home()/'.cache/LLMTactile/risk'/out.name
            out.mkdir(parents=True)
    print('风险规划目录', out, file=sys.stderr, flush=True)
    rows = history(args.risk_history)
    mass = args.mass_kg
    if mass is None or not 0 < mass < np.inf:
        raise ValueError('风险规划需要实测质量 --mass-kg')
    from risk_mvp.frontend import real_astra
    names = asset_names(args.source)
    cupcake = 'cupcake_box' in names
    tiles = []
    with TemporaryDirectory() as tmp:
        image = Path(tmp)/'contacts.png'
        if (root/'contact_views.npz').is_file() or ((root/'capture/capture.json').exists() and D.mask_directory(root).is_dir()):
            tiles = contact_sheet(root, points, image)
        if args.astra_json:
            raw = json.loads(args.astra_json.read_text())
            source = 'astra_json'
        else:
            if not tiles:
                raise ValueError('缺少原始接触图，请重新定位或用 --astra-json 指定同次定位的 Astra 结果')
            print('正在在线查询 Astra 三指耐受力区间', file=sys.stderr, flush=True)
            raw = real_astra.query(image, mass*1000, (np.ptp(obs['points'], axis=0)*1000).round(2).tolist())
            source = 'astra_online'
        labels = real_astra.validated(raw)
    raw.update(source=source, mass_g=mass*1000)
    if source == 'astra_online':
        raw['model'] = real_astra.astra_model.MODEL
    (out/'astra.json').write_text(json.dumps(raw, ensure_ascii=False, indent=2, allow_nan=False))
    region_sheet(tiles, labels, points, obs, out/'astra_regions.png')
    print('Astra 接触区间 (N)', {f: labels['regions'][i]['safe_force_N'] for i,f in enumerate(FINGERS)},
          file=sys.stderr, flush=True)
    if args.censorbayes:
        hazard, info = ensemble_worker(dict(labels=labels, rows=rows,
                                          checkpoint=str(args.censorbayes), group=args.risk_group))
        hazard = np.asarray(hazard, float)
    else:
        hazard, info = posterior(labels, rows, None, None)
    if args.censorbayes is None:
        print('Astra 整体先验中位数 (N)', info['object_median_N'],
              file=sys.stderr, flush=True)
    allocation_mode = 'risk_penalty' if args.risk_eps is None else 'risk'
    result = allocator.Allocator(contacts, 3, mode=allocation_mode).solve(
        allocator.gravity_wrench(mass, np.eye(3)), mu=args.risk_mu, fmax=None,
        margin=.1, hazard=hazard, eps=args.risk_eps, safety=2., slip_reserve=args.slip_reserve)
    vectors = np.asarray(result['f'], dtype=float)
    if vectors.shape != (len(FINGERS), 3) or not np.isfinite(vectors).all():
        raise ValueError('Invalid three-axis allocation')
    # Utilization is relative to the original friction estimate, not the tightened cone.
    unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    normal = np.sum(vectors*unit, axis=1)
    tangent = np.linalg.norm(vectors-normal[:, None]*unit, axis=1)
    utilization = {finger: float(ft/(args.risk_mu*fn)) if fn > 1e-8 else None
                   for finger, ft, fn in zip(FINGERS, tangent, normal, strict=True)}
    info.update(slip_reserve=args.slip_reserve, friction_limit_mu=args.risk_mu*(1-args.slip_reserve),
                planned_friction_utilization=utilization)
    print(f'规划防滑裕量 {args.slip_reserve:.1%}，预计摩擦利用率', utilization, file=sys.stderr, flush=True)
    planned = dict(zip(FINGERS, np.linalg.norm(vectors, axis=1).tolist(), strict=True))
    targets = dict.fromkeys(FINGERS, 0.1) if cupcake else planned.copy()
    info['confidence'] = labels['object']['confidence']
    info['independent_stop'] = not cupcake and bool(names & {'apple', 'asset_apple'})
    info['target_source'] = 'cupcake_box_fixed' if cupcake else 'allocator'
    info['planned_norm_N'] = planned
    info.update(force_metric='norm_of_xyz_delta', target_norm_N=targets)
    info.update(astra_source=source, strength=labels['object']['strength'], mass_kg=mass, mu=args.risk_mu,
                history_count=len(rows), safe_force_N=labels['object']['safe_force_N'],
                regions={f: labels['regions'].get(i, {}).get('label', 'unknown') for i, f in enumerate(FINGERS)},
                allocation_mode=allocation_mode, eps=args.risk_eps, damage_bound=result['damage_prob_bound'], directory=str(out))
    report = dict(info=info, fingers=FINGERS, touch=touch, rows=rows, allocation=result)
    (out/'allocation.json').write_text(json.dumps(report, indent=2, default=lambda x: x.tolist(), allow_nan=False))
    if result['eq_slack'] >= 1e-4:
        missing = result['infeasible']['missing_wrench']
        raise ValueError(f'当前 AC 姿态无法满足力与力矩平衡，竖直力残差 {missing[2]:+.3f} N，'
                         f'详见 {out}/allocation.json')
    if (result['status'] != 'optimal' or not result['feasible'] or
            not all(np.isfinite(n) and n >= -1e-7 for n in result['finger_normal'].values())
            or not np.isfinite(list(targets.values())).all()):
        raise ValueError(f'No feasible AC risk targets: {targets}, see {out}/allocation.json')
    return targets, info


if __name__ == '__main__':
    if os.geteuid() == 0:
        raise SystemExit('The risk inference worker must run as a regular user')
    if sys.argv[1:] != ['ensemble']:
        raise SystemExit('Only local ensemble inference is supported')
    data = json.load(sys.stdin)
    hazard, info = posterior(**data)
    print(json.dumps([hazard.tolist(), info], allow_nan=False))
