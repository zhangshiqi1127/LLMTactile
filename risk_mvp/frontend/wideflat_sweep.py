"""Task grasp-Z2, step 1: can this hand hold the wide flat training objects at all? A fixed sweep of single-attempt
grasp placements (no policy, no retry), run before the coding agent so it starts from what is possible.

Every placement is the grasp library's primitive (finger set, yaw, tilt, height L/M/H, api.library_pose) across the
object's narrow horizontal width (the yaw of the smallest width, as policies/agent_Z.py measures it), or turned
180 deg, shifted inward along the grasp axis and with a hand opening:
  finger_set pinch / tripod / wrap  x  yaw narrow / narrow+180  x  tilt 0 / -20 / -45 / -70  x  height L / M / H
  x  inward 0 / 15 / 30 mm  x  aperture 0 / 0.5 / 1                                          = 648 placements
each on the same --layouts layouts (seed --seed; the same noisy first observation for every placement of a layout),
hold force sufficient at k = --hold-k (as the agent's evaluation). Objects (training split only):
  new_12 thin plastic food container 148x152x51, new_22 metal stationery box 231x99x34 (both: hand touches before
  closing in every task-Z attempt), new_25 kitchen sponge 110x74x28 (agent_Z 58 %, a check that the sweep finds it).
The physics uses each object's convex hull, so the container is a solid block (no wall to pinch).

  python risk_mvp/frontend/wideflat_sweep.py --out outputs/risk_mvp/frontend_Z2/sweep

Writes sweep.json (per placement and object: outcome counts, held rate) and sweep.md (best placements per object,
held rate by each factor, the hand's best).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OBJECTS = ('new_12', 'new_22', 'new_25')
FACTORS = dict(finger_set=('pinch', 'tripod', 'wrap'), flip=(0, 180), tilt=(0, -20, -45, -70), height=('L', 'M', 'H'),
               inward_mm=(0, 15, 30), aperture=(0., .5, 1.))
SEED, LAYOUTS, CHUNK = 11, 4, 96


def configs():
    keys = list(FACTORS)
    return [dict(zip(keys, v)) for v in itertools.product(*FACTORS.values())]


def narrow_yaw(points) -> float:
    """Yaw (deg) of the smallest horizontal width of the measured points (policies/agent_Z.py geometry)."""
    ang = np.linspace(0, np.pi, 90, endpoint=False)
    w = np.ptp(np.asarray(points, float)[:, :2]@np.stack([np.cos(ang), np.sin(ang)], 1).T, axis=0)
    return float(np.rad2deg(ang[np.argmin(w)]))


def placement(cfg: dict, obs: dict) -> dict:
    from risk_mvp.frontend.api import library_pose
    pts = np.asarray(obs['points'], float)
    c = (pts.min(0)+pts.max(0))/2                       # bounding-box centre of the measured points
    yaw = narrow_yaw(pts)+cfg['flip']
    p = library_pose(dict(obs, points=pts-c), cfg['finger_set'], yaw, cfg['tilt'], cfg['height'])
    a = np.deg2rad(yaw)
    p['offset'] = np.asarray(p['offset'])+c-cfg['inward_mm']/1000*np.array([np.cos(a), np.sin(a), 0.])
    p['aperture'] = float(cfg['aperture'])
    return p


def sweep_object(oid, cfgs, n_layouts, seed, hold_k, backend='gpu', chunk=CHUNK, log=print) -> list:
    """Outcome counts of every placement on one object (one attempt each, n_layouts layouts)."""
    from risk_mvp.frontend import api, harness as H
    from risk_mvp.grasp import library as L
    base = H.layouts(oid, n_layouts, seed)
    jobs = [(i, l) for i in range(len(cfgs)) for l in base]          # (placement, layout)
    by_fs = {fs: [j for j in jobs if cfgs[j[0]]['finger_set'] == fs] for fs in FACTORS['finger_set']}
    runner = H.SimRunner(oid, base[:1]*chunk, backend=backend, hold='sufficient', hold_k=hold_k)
    obs = {l['layout']: api.observe(runner.sc.center0+np.array([*l['shift_xy'], 0.]),
                                    L.world_verts(runner.hull, l['yaw_deg']),
                                    H.rng_for(seed, oid, l['layout'], 'obs', 0)) for l in base}
    out = [Counter() for _ in cfgs]
    for fs, js in by_fs.items():
        for s in range(0, len(js), chunk):
            part = js[s:s+chunk]
            lays = [dict(l, layout=e) for e, (_, l) in enumerate(part)]
            lays += [dict(base[0], layout=e) for e in range(len(lays), chunk)]   # unused envs (no plan)
            runner.lays = lays
            runner.centers = np.array([runner.sc.center0+np.array([*l['shift_xy'], 0.]) for l in lays])
            plans = {}
            for e, (i, l) in enumerate(part):
                p, err = api.validate(placement(cfgs[i], obs[l['layout']]))
                if p is None:
                    out[i]['invalid_plan'] += 1
                    continue
                p['center_meas'] = obs[l['layout']]['center']
                plans[e] = p
            rows = runner.run(plans) if plans else {}
            for e, row in rows.items():
                out[part[e][0]][H.outcome_of(row)] += 1
            log(f'  {oid} {fs} {s+len(part)}/{len(js)}', flush=True)
    del runner
    return [dict(c) for c in out]


def summarize(cfgs, counts: dict, n_layouts: int) -> dict:
    """counts: object -> list of outcome Counters per placement."""
    res = {}
    for oid, cs in counts.items():
        held = np.array([c.get('held', 0)/n_layouts for c in cs])
        order = np.argsort(-held, kind='stable')
        by = {k: {str(v): round(float(held[[i for i, c in enumerate(cfgs) if c[k] == v]].mean()), 3) for v in vals}
              for k, vals in FACTORS.items()}
        total = Counter()
        for c in cs:
            total.update(c)
        res[oid] = dict(best_held=round(float(held.max()), 3), n_placements_any_held=int((held > 0).sum()),
                        top=[dict(cfgs[i], held=round(float(held[i]), 3), outcomes=cs[i]) for i in order[:15]],
                        held_by_factor=by, outcomes_all=dict(total))
    return res


def markdown(res: dict, n_layouts: int, seed: int, hold_k: float) -> str:
    lines = [f'# Wide flat objects: placement sweep ({len(configs())} placements x {n_layouts} layouts, seed {seed}, '
             f'one attempt, hold sufficient k={hold_k:g})', '']
    for oid, r in res.items():
        lines += [f'## {oid}: best held {r["best_held"]:.0%}, placements with any hold {r["n_placements_any_held"]}',
                  '', 'all attempts: '+', '.join(f'{k} {v}' for k, v in sorted(r['outcomes_all'].items(),
                                                                          key=lambda kv: -kv[1])), '',
                  '| finger set | flip | tilt | height | inward mm | aperture | held | outcomes |', '|'+'---|'*8]
        for t in r['top']:
            lines.append(f'| {t["finger_set"]} | {t["flip"]} | {t["tilt"]} | {t["height"]} | {t["inward_mm"]} | '
                         f'{t["aperture"]:g} | {t["held"]:.0%} | '
                         + ', '.join(f'{k} {v}' for k, v in sorted(t['outcomes'].items(), key=lambda kv: -kv[1]))
                         + ' |')
        lines += ['', 'held rate by factor (mean over the other factors): '
                  + '; '.join(f'{k} '+' / '.join(f'{v} {x:.0%}' for v, x in d.items())
                              for k, d in r['held_by_factor'].items()), '']
    return '\n'.join(lines)+'\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--objects', nargs='*', default=list(OBJECTS))
    ap.add_argument('--layouts', type=int, default=LAYOUTS)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--hold-k', type=float, default=float(os.environ.get('FRONTEND_HOLD_K', 8.)))
    ap.add_argument('--chunk', type=int, default=CHUNK, help='parallel envs per episode')
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args(argv)
    from risk_mvp.frontend import harness as H, x5
    x5.install()
    bad = set(a.objects)-set(H.SPLITS['train'])
    if bad:
        sys.exit(f'training objects only: {sorted(bad)}')
    cfgs = configs()
    counts = {o: sweep_object(o, cfgs, a.layouts, a.seed, a.hold_k, a.backend, a.chunk) for o in a.objects}
    res = summarize(cfgs, counts, a.layouts)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'sweep.json').write_text(json.dumps(dict(seed=a.seed, layouts=a.layouts, hold_k=a.hold_k, factors=FACTORS,
                                                    configs=cfgs, counts=counts, summary=res), indent=1)+'\n')
    md = markdown(res, a.layouts, a.seed, a.hold_k)
    (a.out/'sweep.md').write_text(md)
    print(md)
    print('WROTE', a.out/'sweep.json')


if __name__ == '__main__':
    main()
