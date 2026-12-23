"""Task grasp-AI: the fixed 15 phone-reconstructed benchmark objects in the grasp evaluation, and the slip reflex
test on them (slip_reflex.py).

Objects: the entries of dataset_release/52/manifest.json whose model is under risk_mvp/assets/phone_capture_dataset_v1
(7 replace an object of the 48, 8 are new). Each becomes a rigid object of the grasp line under its own id ph_<folder>
(the 48-object ids keep their old models):
  mesh    the manifest's 'path' GLB, written as <assets>/ph_<folder>/google_16k/textured.obj (what objects.load reads;
          physics uses its convex hull). Files marked +Y in info.json use rx+90. Otherwise, of scale 1 / 0.001 and the rotations
          identity, +90 deg / -90 deg about x (glTF is y up), the first whose extents match the manifest's bbox_mm
          (height = z, the two others in any order) within SIZE_TOL is used; none: the object is reported, not used.
  rest    prepare drops each object on the table; one that rolls or tips over (> 10 deg or > 10 mm) is turned to the pose
          it came to rest in and dropped again, up to REST_ROUNDS times (task grasp-AI: bulb, apple, kiwi, squeeze toy
          rolled from the manifest's pose). The written model is in that resting pose.
  mass    parameters.mass_g (weighed); per layout x0.8-1.2 like every object (harness.layouts).
  damage  parameters.damage_force_N (the user-reviewed ranges, dataset_release/52/damage-ranking.json), a category
          'phone:<id>': each layout's hidden threshold is log-uniform in it (eval_stages --damage). Read the
          published ranges directly, including the reviewed crisps and cupcake liner settings.
  friction  by default per layout 0.6-1.0. For the recorded asset profile, use eval --asset-friction -- run ... .
          Uses the selected XHand estimate or the recorded fallback prior. Never passed to the policy.
  soft    the soft objects are the kitchen sponge, the mini bread and the squeeze toy (SOFT_IDS, user, 2026-12-20).
          The fixed split contains those three. The unsplit pool includes four more. These objects are
          rigid when PoseCoder and the translator are trained; end-to-end tests are to simulate them soft (FEM), broken
          when the deformation d (as soft_grasp / SoftVTBench) exceeds SOFT_TAU_PCT, 10 % for all three (user).
          Reported together with the rigid ones, marked.
  support as on the real robot (user, 2026-12-20, the crisp study of task grasp-AO): the crisp lies crest up (the
          convex side up, the rim down, like a dome) on a fixed 5 x 5 x 5 cm cube (SUPPORTS; the object's 'stand' of
          objects.CATALOG, its post built as a box by scene.py). Crest up: of the two faces, the one with the rim below
          the middle (z falling with the distance from the vertical axis) is put up (CREST_UP); the resting-pose loop
          keeps it (a 180 deg flip is not taken). The hand touching the cube is not counted as 'table'.
Splits (docs/dataset_phone15_split.json, random 12 / 3, user's request): 'phone_train' (seed 3000) and 'phone_test'
(seed 4000, scored only with FRONTEND_HOLDOUT=1, like the 48's holdout) in harness.SPLITS for this process only.

  python risk_mvp/frontend/phone15.py prepare --out $P/prepare                 # convert + size / settle check
  python risk_mvp/frontend/phone15.py prepare --unsplit-only --no-settle --out $P/unsplit  # new assets, no split change
  python risk_mvp/frontend/phone15.py astra -- render --objects ... --out $P/astra   (astra_props.py, the 15 installed)
  python risk_mvp/frontend/phone15.py eval -- run --policy $POL --split phone_train --hold ... --damage --out $P/<run>
  python risk_mvp/frontend/phone15.py table --runs own=$P/own k8=$P/k8 fb=$P/fb fb_slip=$P/fb_slip --out $P/table
The coding agent's view (task grasp-AN, training PoseCoder on the 12 training objects):
  python risk_mvp/frontend/phone15.py dev -- run --policy risk_mvp/frontend/policy.py --split train --out ...
  python risk_mvp/frontend/phone15.py dev -- obs --out outputs/risk_mvp/frontend/obs_train_seed0.pkl
  python risk_mvp/frontend/phone15.py diag -- run --policy ... --seed 0 --out ...     (drop_diag.py)
  'train' is the 12 training objects at seed 0 by default (the agent: --seed 0 or 1; the task script: phone_train,
  seed 3000); without FRONTEND_HOLDOUT=1 every other split (phone_test, the 48's holdout / extra) is removed, so
  it cannot be chosen.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PHONE19_MANIFEST = ROOT/'dataset_release/51/manifest.json'
MANIFEST = ROOT/'dataset_release/52/manifest.json'
PHONE_DIR = 'phone_capture_dataset_v1'
SPLIT_FILE = ROOT/'docs/dataset_phone15_split.json'
SPLIT_SEEDS = dict(phone_train=3000, phone_test=4000)
SIZE_TOL_MM, SIZE_TOL_REL = 3., .03
SETTLE_STEPS = 100
UNSTABLE_TILT_DEG, UNSTABLE_DRIFT_MM = 10., 10.
REST_ROUNDS = 3
SUPPORTS = {'ph_crisps': .05}       # cube edge (m): the object lies on it, centred
CREST_UP = ('ph_crisps',)
GROUP_CATEGORY = {'局部易损': 'soft_fruit', '薄壁与脆弱结构': 'paper_cup', '坚固物体': 'sturdy', '柔软可压缩': 'bread'}


# ---------------------------------------------------------------- objects
def resolve(rel: str) -> Path:
    """Asset path as the dataset README says: under risk_mvp/assets/dataset_44_snapshot_v1/ first, else the repo root."""
    p = Path(rel)
    if p.is_absolute():
        return p
    snap = ROOT/'risk_mvp/assets/dataset_44_snapshot_v1'/p
    return snap if snap.exists() else ROOT/p


def phone_objects(manifest: Path = MANIFEST, *, include_unsplit=False, asset_damage=False) -> dict:
    """The fixed phone15 benchmark by default. Optionally include the new, unassigned phone meshes.
    {sim id: entry}, entry = dict(dataset_id, name, group, deformable, glb, mass_g, bbox_mm,
    damage_N)."""
    out = {}
    data = json.loads(Path(manifest).read_text())
    frozen = data.get('phone_integration', {}).get('simulation_policy', {}).get('benchmark_damage_N', {})
    unsplit = set(data.get('phone_integration', {}).get('unsplit_ids', ()))
    for o in data['objects']:
        path = (o.get('asset_paths') or {}).get('path') or ''
        if o['id'] in unsplit:
            if not include_unsplit:
                continue
            if not path or Path(path).parent.as_posix() != o.get('source_package'):
                raise ValueError(f"Invalid unsplit phone asset: {o['id']}")
        elif f'/{PHONE_DIR}/' not in path:
            continue
        p = o['parameters']
        dmg = (p.get('damage_force_N') or {}).get('value')
        sid = 'ph_'+Path(path).parent.name.lower()
        if not asset_damage and sid in frozen:
            dmg = frozen[sid]
        if sid in out:
            raise ValueError(f'Duplicate phone asset: {sid}')
        out[sid] = dict(dataset_id=o['id'], name=o['name'], group=o['group'],
                        deformable=o['representation'] == 'deformable_candidate', glb=path,
                        mass_g=float(p['mass_g']['value']), bbox_mm=[float(x) for x in p['bbox_mm']['value']],
                        damage_N=[float(x) for x in (dmg or ())] or None)
    return out


SOFT_IDS = ('ph_sponge', 'ph_mini_bread', 'ph_squeeze_toy')
# The original split and soft benchmark still cover only the original 15.
PHONE19_SOFT_IDS = (*SOFT_IDS, 'ph_tofu')
PHONE27_SOFT_IDS = (*PHONE19_SOFT_IDS, 'ph_cupcake', 'ph_stuffed_toy', 'ph_thin_plastic_cup')
SOFT_TAU_PCT = {s: 10. for s in SOFT_IDS}   # FEM damage: max deformation d > 10 % (user, 2026-12-20)


def deformable_ids(objs: dict = None) -> set:
    """Keep the fixed three for phone15 and include unsplit soft candidates only on request."""
    objs = objs or phone_objects()
    return {s for s in objs if s in PHONE27_SOFT_IDS}


def install(manifest: Path = MANIFEST, *, include_unsplit=False, asset_damage=False) -> dict:
    """objects.CATALOG entries, damage categories and split 'phone' (this process only), and the slip-reflex hold
    modes. Raises if an object has no damage range."""
    from risk_mvp import objects as O
    from risk_mvp.frontend import harness as H, slip_reflex
    import risk_mvp.grasp  # noqa: F401
    objs = phone_objects(manifest, include_unsplit=include_unsplit, asset_damage=asset_damage)
    missing = [s for s, e in objs.items() if not e['damage_N']]
    if missing:
        raise SystemExit(f'no damage_force_N in the manifest for {missing}')
    for sid, e in objs.items():
        cat = f'phone:{sid}'
        O.CATEGORIES[cat] = tuple(sorted(e['damage_N']))
        O.CATALOG[sid] = dict(category=cat, mass_kg=e['mass_g']/1000., cue='crease', group=e['group'],
                              conditions=('plain',), mass_mode='catalog')
        if sid in SUPPORTS:
            a = SUPPORTS[sid]
            O.CATALOG[sid]['stand'] = dict(lift=a, posts=[(0., 0., a, a/2)], box=True)
    sp = json.loads(SPLIT_FILE.read_text())
    for name, key in (('phone_train', 'train'), ('phone_test', 'test')):
        H.SPLITS[name] = tuple(e['id'] for e in sp[key])
        H.SPLIT_SEED[name] = SPLIT_SEEDS[name]
    benchmark = phone_objects(manifest) if include_unsplit else objs
    if sorted(H.SPLITS['phone_train']+H.SPLITS['phone_test']) != sorted(benchmark):
        raise SystemExit(f'{SPLIT_FILE} does not split the 15 phone objects')
    H.SCORED_BY_TASK = tuple(dict.fromkeys((*H.SCORED_BY_TASK, 'phone_test')))
    slip_reflex.install()
    return objs


def rim_up(verts) -> float:
    """Correlation of height with the distance from the vertical axis through the bounding-box centre: > 0 when the
    rim is above the middle (curved side down)."""
    v = np.asarray(verts, float)
    c = (v.min(0)+v.max(0))/2
    r = np.linalg.norm(v[:, :2]-c[:2], axis=1)
    return float(np.corrcoef(r, v[:, 2])[0, 1])


# ---------------------------------------------------------------- conversion
def _rx(deg):
    a = np.radians(deg)
    T = np.eye(4)
    T[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return T


def size_error_mm(extent_mm, bbox_mm) -> float:
    """Height (z) against bbox z, the two horizontal extents against the other two in any order."""
    e, b = np.asarray(extent_mm, float), np.asarray(bbox_mm, float)
    return float(max(abs(e[2]-b[2]), *np.abs(np.sort(e[:2])-np.sort(b[:2]))))


def choose_frame(mesh, bbox_mm, *, y_up=False):
    """(scale, rotation name, 4x4, error mm) of the first candidate frame that matches bbox_mm, else the best one."""
    cands = []
    # Explicit GLB axes take precedence for near-spherical objects.
    frames = [('rx+90', _rx(90))] if y_up else [('identity', np.eye(4)), ('rx+90', _rx(90)), ('rx-90', _rx(-90))]
    for scale in (1., .001):
        for name, T in frames:
            S = np.diag([scale, scale, scale, 1.])@T
            v = (np.c_[mesh.vertices, np.ones(len(mesh.vertices))]@S.T)[:, :3]
            ext = (v.max(0)-v.min(0))*1000
            err = size_error_mm(ext, bbox_mm)
            cands.append((scale, name, S, err))
            if err <= max(SIZE_TOL_MM, SIZE_TOL_REL*max(bbox_mm)):
                return scale, name, S, err, True
    best = min(cands, key=lambda c: c[3])
    return (*best, False)


def convert(sid: str, glb: Path, bbox_mm, assets: Path = None, rest_R=None) -> dict:
    """<assets>/<sid>/google_16k/textured.obj (+ mtl, texture) from the GLB in the chosen frame, then turned by rest_R
    (3x3, the resting pose found by cmd_prepare; None: none), bottom at z = 0."""
    import trimesh
    from risk_mvp import objects as O
    m = trimesh.load(str(glb), force='mesh')
    info = Path(glb).with_name('info.json')
    y_up = info.is_file() and json.loads(info.read_text()).get('glb_up') == '+Y'
    scale, name, S, err, ok = choose_frame(m, bbox_mm, y_up=y_up)
    m.apply_transform(S)
    flipped = False
    if sid in CREST_UP and rest_R is None and rim_up(m.vertices) > 0:
        m.apply_transform(_rx(180))                    # crest up, rim down (SUPPORTS)
        flipped = True
    if rest_R is not None:
        T = np.eye(4)
        T[:3, :3] = np.asarray(rest_R, float)
        m.apply_transform(T)
    m.apply_translation([-m.bounds.mean(0)[0], -m.bounds.mean(0)[1], -m.bounds[0, 2]])
    out = Path(assets or O.ASSETS)/sid/'google_16k'
    out.mkdir(parents=True, exist_ok=True)
    text, files = trimesh.exchange.obj.export_obj(m, include_texture=True, mtl_name='textured.mtl', return_texture=True)
    (out/'textured.obj').write_text(text)
    for fname, data in files.items():
        if fname.endswith('.mtl'):                     # full-strength texture, as x5.convert
            data = b'\n'.join(l for l in data.split(b'\n') if not l.startswith((b'Ka', b'Kd', b'Ks')))
            data = data.replace(b'newmtl material_0', b'newmtl material_0\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0')
        (out/fname).write_bytes(data)
    return dict(obj=str(out/'textured.obj'), scale=scale, rotation=name+(' +flip' if flipped else ''),
                size_err_mm=round(err, 2), size_ok=bool(ok),
                extent_mm=np.round((m.bounds[1]-m.bounds[0])*1000, 1).tolist())


def settle(sid: str, backend: str = 'gpu') -> dict:
    """Drop the object on the table in the grasp scene (hand at home), SETTLE_STEPS control ticks: drift, sink, tilt,
    stable, and its settled rotation '_R' (object frame -> world)."""
    from risk_mvp.scene import GraspScene
    sc = GraspScene(sid, 1, backend=backend)
    sc.reset()
    sc.step(sc.target, SETTLE_STEPS)
    p, R = sc.object_pose()
    r = dict(drift_mm=round(float(np.linalg.norm(p[0, :2]-sc.center0[:2])*1000), 2),
             dz_mm=round(float((p[0, 2]-sc.center0[2])*1000), 2),
             tilt_deg=round(float(np.degrees(np.arccos(np.clip(R[0, 2, 2], -1, 1)))), 2), _R=R[0].tolist())
    r['stable'] = bool(r['tilt_deg'] <= UNSTABLE_TILT_DEG and r['drift_mm'] <= UNSTABLE_DRIFT_MM)
    try:
        sc.scene.destroy()
    except Exception:                                   # noqa: BLE001
        pass
    return r


def cmd_prepare(a):
    from risk_mvp import objects as O
    objs = install(a.manifest, include_unsplit=a.unsplit_only)
    if a.unsplit_only:
        benchmark = phone_objects(a.manifest)
        objs = {s: e for s, e in objs.items() if s not in benchmark}
        if not objs:
            raise SystemExit('No unsplit phone assets')
    a.out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for sid, e in objs.items():
        glb = resolve(e['glb'])
        if not glb.exists():
            rows[sid] = dict(name=e['name'], error=f'missing {glb} (git lfs pull + unzip the dataset package)')
            continue
        rows[sid] = dict(name=e['name'], dataset_id=e['dataset_id'], deformable=e['deformable'], mass_g=e['mass_g'],
                         bbox_mm=e['bbox_mm'], damage_N=e['damage_N'], **convert(sid, glb, e['bbox_mm']))
    if not a.no_settle:
        for sid, r in rows.items():
            if 'error' in r or not r['size_ok']:
                continue
            r.update(settle(sid, a.backend))
            if sid in CREST_UP:        # a crest-up crisp may rock: usable while it stays on its support
                r['stable'] = bool(r['drift_mm'] <= UNSTABLE_DRIFT_MM and r['dz_mm'] > -20.)
            # resting pose (task grasp-AI, user's decision): an object that rolls or tips over on the table is turned to
            # the pose it settled in, and settled again, up to REST_ROUNDS times. Mass, size, damage range unchanged.
            rest_R, first = np.eye(3), dict(r)
            for k in range(REST_ROUNDS):
                if r['stable'] or sid in CREST_UP:         # crest up stays (a rocking crisp is reported)
                    break
                rest_R = np.asarray(r.pop('_R'), float)@rest_R
                conv = convert(sid, resolve(objs[sid]['glb']), objs[sid]['bbox_mm'], rest_R=rest_R)
                r.update(extent_mm=conv['extent_mm'], rest_rounds=k+1, rest_R=np.round(rest_R, 5).tolist(),
                         before_rest={x: first[x] for x in ('drift_mm', 'dz_mm', 'tilt_deg')})
                r.update(settle(sid, a.backend))
            r.pop('_R', None)
    (a.out/'prepare.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False)+'\n')
    lines = [f'{"id":22s} {"name":10s} {"soft":>4s} {"mass g":>7s} {"frame":>14s} {"extent mm":>18s} {"err":>5s} '
             f'{"drift":>6s} {"tilt":>6s}']
    for sid, r in rows.items():
        if 'error' in r:
            lines.append(f'{sid:22s} {r["name"]:10s} ERROR {r["error"]}')
            continue
        lines.append(f"{sid:22s} {r['name']:10s} {'yes' if r['deformable'] else 'no':>4s} {r['mass_g']:7.1f} "
                     f"{r['rotation']+' x'+format(r['scale'], 'g'):>14s} {'x'.join(f'{x:.0f}' for x in r['extent_mm']):>18s} "
                     f"{r['size_err_mm']:5.1f} {r.get('drift_mm', float('nan')):6.1f} {r.get('tilt_deg', float('nan')):6.1f}"
                     + ('' if r['size_ok'] else '  SIZE') + ('  UNSTABLE' if r.get('stable') is False else '')
                     + (f"  rest pose ({r['rest_rounds']} round(s); before: drift {r['before_rest']['drift_mm']:.1f} "
                        f"tilt {r['before_rest']['tilt_deg']:.1f})" if r.get('rest_rounds') else ''))
    bad = [s for s, r in rows.items() if 'error' in r or not r['size_ok'] or r.get('stable') is False]
    lines.append(f'not usable: {bad or "none"}')
    (a.out/'prepare.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


# ---------------------------------------------------------------- runs
def asset_layouts(original, objs, manifest):
    """Keep layout draws (including damage) identical, overriding only phone friction."""
    records = {o['id']: o['parameters'] for o in json.loads(Path(manifest).read_text())['objects']}
    values = {}
    for sid, item in objs.items():
        params = records[item['dataset_id']]
        contact = params.get('simulation_friction') or params.get('xhand_contact_friction')
        mu = float((contact or params['reference_friction'])['value'])
        if not np.isfinite(mu) or mu <= 0:
            raise ValueError(f'{sid} 食指摩擦值无效')
        values[sid] = mu

    def layouts(oid, n, seed):
        rows = original(oid, n, seed)
        if oid not in values:
            return rows
        return [dict(row, mu=values[oid]) for row in rows]
    return layouts


def cmd_eval(a):
    from unittest.mock import patch
    objs = install(a.manifest, asset_damage=a.asset_damage)
    if a.asset_damage:
        print('采用当前资产的损伤情景区间。此开关只设置区间，不启用损伤判定。')
    from risk_mvp.frontend import eval_stages, harness as H
    sys.argv = ['eval_stages.py']+a.rest
    if a.asset_friction:
        print('使用实物参数包中的摩擦值，缺少候选的物体沿用原参考。')
        with patch.object(H, 'layouts', asset_layouts(H.layouts, objs, a.manifest)):
            eval_stages.main()
    else:
        eval_stages.main()


AGENT_SEEDS = (0, 1)


def dev_view(manifest: Path = MANIFEST) -> dict:
    """install() plus split 'train' = the 12 training objects (seed 0) for the coding agent; without FRONTEND_HOLDOUT=1
    the other splits are dropped."""
    import os
    from risk_mvp.frontend import harness as H
    objs = install(manifest)
    H.SPLITS['train'] = H.SPLITS['phone_train']
    H.SPLIT_SEED['train'] = AGENT_SEEDS[0]
    if os.environ.get('FRONTEND_HOLDOUT') != '1':
        for k in [k for k in H.SPLITS if k != 'train']:
            del H.SPLITS[k]
    return objs


def cmd_dev(a):
    dev_view(a.manifest)
    from risk_mvp.frontend import eval_stages
    sys.argv = ['eval_stages.py']+a.rest
    eval_stages.main()


def cmd_diag(a):
    """drop_diag.py on the training objects (its x5.install, which would put the 48's split back, is skipped)."""
    from risk_mvp.frontend import harness as H, drop_diag, x5
    dev_view(a.manifest)
    x5.install = lambda *args, **kw: None
    drop_diag.OBJECTS = tuple(H.SPLITS['train'])
    drop_diag.main(a.rest)


def cmd_astra(a):
    install(a.manifest)
    from risk_mvp.frontend import astra_props
    sys.argv = ['astra_props.py']+a.rest
    astra_props.main()


LOST = ('lost_lift', 'lost_hold', 'no_lift', 'lost_close')
LIFTED_M = .035                    # library.held's lift: a lost attempt still this high had a finger slide off


def finger_off(rec) -> bool:
    """A dropped attempt whose object was still lifted at the end: a pressing finger slid off, the object stayed."""
    return rec['final'] in LOST and bool(rec['attempts']) and (rec['attempts'][-1].get('lift_m') or 0.) > LIFTED_M


def rates(recs) -> dict:
    n = len(recs)
    if not n:
        return dict(n=0)
    c = Counter(r['final'] for r in recs)
    off = sum(finger_off(r) for r in recs)
    dropped = sum(c[o] for o in LOST)
    return dict(n=n, held=c['held']/n, broke=c['broke']/n, dropped=dropped/n, finger_off=off/n, fell=(dropped-off)/n,
                abort=c['abort']/n,
                no_grasp=(n-c['held']-c['broke']-c['abort']-sum(c[o] for o in LOST))/n)


def reflex_stats(recs) -> dict:
    """Over the allocated attempts: how often friction use passed R_TARGET (would fire, in moduleB_fb), corrections,
    at limit, trigger tick after the lift start, lead before the first loss; false alarms = triggers / abort flags on
    attempts that held; r_max (largest friction use before any loss) on held vs lost attempts."""
    rows = [(r['final'], r['attempts'][-1].get('force_module')) for r in recs if r['attempts']]
    rows = [(o, f) for o, f in rows if f and str(f.get('mode', '')).startswith('moduleB_fb') and f.get('allocated')]
    if not rows:
        return {}
    fm = [f for _, f in rows]
    trig = [f for f in fm if f['first_trigger_tick'] is not None]
    lead = [f['loss_tick']-f['first_trigger_tick'] for f in trig if f['loss_tick'] is not None]
    held = [f for o, f in rows if o == 'held']
    lost = [f for o, f in rows if o in LOST or o == 'abort']
    med = (lambda v: round(float(np.median(v)), 3) if v else None)
    return dict(triggered=len(trig)/len(fm), corrected=sum(f['corrections'] > 0 for f in fm)/len(fm),
                at_limit=sum(f['at_limit'] for f in fm)/len(fm),
                first_trigger_tick_median=med([f['first_trigger_tick'] for f in trig]),
                lead_ticks_median=med(lead), n_lost_after_trigger=len(lead),
                held_triggered=sum(f['first_trigger_tick'] is not None for f in held)/len(held) if held else None,
                held_abort_flag=sum(f['abort'] for f in held)/len(held) if held else None,
                r_max_held_median=med([f['r_max'] for f in held]), r_max_lost_median=med([f['r_max'] for f in lost]),
                tightened=sum((f.get('tightens') or 0) > 0 for f in fm)/len(fm),
                tightens_median=med([f.get('tightens') or 0 for f in fm]),
                held_tightened=sum((f.get('tightens') or 0) > 0 for f in held)/len(held) if held else None,
                tighten_rejected=sum((f.get('tighten_rejected') or 0) > 0 for f in fm)/len(fm))


def cmd_table(a):
    objs = phone_objects(a.manifest)
    soft = deformable_ids(objs)
    runs = {}
    for spec in a.runs:
        label, d = spec.split('=', 1)
        runs.setdefault(label, []).extend(      # a label given twice: the runs' records together (other objects)
            x for x in json.loads((Path(d)/'results.json').read_text())['records']
            if not (a.rigid_only and x['object'] in soft))
    if a.rigid_only:                       # the soft objects left out (user, 2026-12-21: until FEM is connected)
        objs = {k: v for k, v in objs.items() if k not in soft}
    out = dict(groups={}, objects={}, rigid_only=bool(a.rigid_only))
    lines = [f'{"run":14s} {"group":16s} {"n":>4s} {"held":>6s} {"broke":>6s} {"drop":>6s} {"f.off":>6s} {"fell":>6s} '
             f'{"abort":>6s} {"no grasp":>8s}']
    for label, recs in runs.items():
        for gname, sel in (('all objects', lambda o: True),):
            r = rates([x for x in recs if sel(x['object'])])
            out['groups'][f'{label}/{gname}'] = r
            if r['n']:
                lines.append(f"{label:14s} {gname:16s} {r['n']:4d} {r['held']:6.0%} {r['broke']:6.0%} {r['dropped']:6.0%} "
                             f"{r['finger_off']:6.0%} {r['fell']:6.0%} {r['abort']:6.0%} {r['no_grasp']:8.0%}")
        st = reflex_stats(recs)
        if st:
            out['groups'][f'{label}/reflex'] = st
            lines.append(f'{label:14s} reflex: ' + ', '.join(f'{k} {v:.2f}' if isinstance(v, float) else f'{k} {v}'
                                                            for k, v in st.items()))
    lines.append('')
    lines.append(f'{"object":22s} {"name":10s} {"mass g":>7s} ' + ' '.join(f'{l:>26s}' for l in runs))
    for sid, e in sorted(objs.items(), key=lambda kv: -kv[1]['mass_g']):
        cells = []
        for label, recs in runs.items():
            r = rates([x for x in recs if x['object'] == sid])
            out['objects'].setdefault(sid, {})[label] = r
            cells.append(f"{r['held']:4.0%}/{r['broke']:3.0%}/{r['finger_off']:3.0%}/{r['fell']:3.0%}/{r['abort']:3.0%}"
                         if r['n'] else '-')
        lines.append(f"{sid:22s} {e['name']:10s} {e['mass_g']:7.1f} " + ' '.join(f'{c:>26s}' for c in cells)
                     + ('  (soft, simulated rigid)' if sid in soft else ''))
    lines.append('cells: held / broke / finger slid off (object still lifted) / object fell / abort; '
                 + ('rigid objects only (the soft ones left out)' if a.rigid_only else
                    'rigid and soft together, the soft objects simulated rigid (marked)'))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'table.json').write_text(json.dumps(out, indent=1, ensure_ascii=False)+'\n')
    (a.out/'table.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


PHASES = ('close', 'lift', 'hold')


def cmd_signals(a):
    """Pack eval_stages --trace output (traces/<object>.pkl: each layout's last attempt, per tick from TRACE_PRE ticks
    before the lift) with each layout's outcome into <run>/signals.npz, small enough to upload (NPZ=1 share.sh):
    object, layout, final outcome, phase code per tick (0 close, 1 lift, 2 hold, -1 padding), object position and
    rotation in the wrist frame, per-finger normal / tangential force and contact; NaN-padded to the longest trace."""
    import pickle
    run = Path(a.run)
    recs = {(r['object'], r['layout']): r for r in json.loads((run/'results.json').read_text())['records']}
    items = []
    for f in sorted((run/'traces').glob('*.pkl')):
        with open(f, 'rb') as fh:
            tr = pickle.load(fh)
        for lay, t in tr.items():
            if t is not None and (f.stem, lay) in recs:
                items.append((f.stem, lay, t))
    if not items:
        raise SystemExit(f'no traces in {run}/traces')
    T = max(len(t['phase']) for *_, t in items)
    k = max(np.asarray(t['fn']).shape[1] for *_, t in items)
    N = len(items)
    out = dict(object=np.array([o for o, _, _ in items]), layout=np.array([l for _, l, _ in items]),
               final=np.array([recs[(o, l)]['final'] for o, l, _ in items]),
               fingers=np.array([','.join(t['fingers']) for *_, t in items]),
               phase=np.full((N, T), -1, np.int8), rel_pos=np.full((N, T, 3), np.nan, np.float32),
               rel_R=np.full((N, T, 3, 3), np.nan, np.float32), fn=np.full((N, T, k), np.nan, np.float32),
               ft=np.full((N, T, k), np.nan, np.float32), has=np.zeros((N, T, k), bool))
    for i, (_, _, t) in enumerate(items):
        n = len(t['phase'])
        out['phase'][i, :n] = [PHASES.index(p) if p in PHASES else -1 for p in t['phase']]
        for key in ('rel_pos', 'rel_R'):
            out[key][i, :n] = t[key]
        m = np.asarray(t['fn']).shape[1]
        for key in ('fn', 'ft', 'has'):
            out[key][i, :n, :m] = t[key]
    np.savez_compressed(run/'signals.npz', **out)
    print(f'WROTE {run/"signals.npz"} ({N} attempts, {T} ticks)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, default=MANIFEST)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--backend', default='gpu')
    p.add_argument('--no-settle', action='store_true')
    p.add_argument('--unsplit-only', action='store_true', help='prepare only phone meshes outside phone15')
    for name in ('eval', 'astra', 'dev', 'diag'):
        s = sub.add_parser(name)
        if name == 'eval':
            s.add_argument('--asset-damage', action='store_true', help='使用发布资产的损伤区间，默认保留原 15 件基准设置')
            s.add_argument('--asset-friction', action='store_true', help='按实物配置使用固定摩擦，保留原随机布局')
        s.add_argument('rest', nargs=argparse.REMAINDER)
    g = sub.add_parser('signals', help='pack --trace output with outcomes into <run>/signals.npz')
    g.add_argument('--run', required=True)
    t = sub.add_parser('table')
    t.add_argument('--runs', nargs='+', required=True, help='label=results_dir (a label twice: merged)')
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--rigid-only', action='store_true', help='leave the soft objects (SOFT_IDS) out of every run')
    a = ap.parse_args(argv)
    if getattr(a, 'rest', None) and a.rest[0] == '--':
        a.rest = a.rest[1:]
    dict(prepare=cmd_prepare, eval=cmd_eval, astra=cmd_astra, table=cmd_table, signals=cmd_signals, dev=cmd_dev,
         diag=cmd_diag)[a.cmd](a)


if __name__ == '__main__':
    main()
