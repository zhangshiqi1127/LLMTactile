"""Task 2026-12-15-grasp-AD (measurement): where does the hand's force on the object go?

The AA program presses with the thumb, index and middle distal links only (the only links under force control and
measured); ring and little finger close by position, the palm is not measured. This script measures, for every grasp,
the contact force on the object split by hand part:

  thumb, index, middle   distal links (link2, the finger tip merged in): the measured, force-controlled ones
  ring, pinky            distal links of ring and little finger (tactile on the real hand, not measured here)
  proximal               every other finger link (link1, bend links)
  palm                   right_hand_link (no tactile)
  arm                    any other robot link

per part: |F| = sum of contact force magnitudes on the object, and Fz = the upward component of the summed force on
the object (who carries the weight). Read at the last tick of the close and averaged over the hold.

Same layouts and force rule as the evaluation (first attempt only, hold='sufficient', k = --hold-k).
No locked file is changed: the scene's finger_contacts is wrapped on this script's runner only.

  python risk_mvp/frontend/load_split.py run --seed 7 --hold-k 8 --out $D        (default: all training objects)
  python risk_mvp/frontend/load_split.py report --out $D
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PARTS = ('thumb', 'index', 'middle', 'ring', 'pinky', 'proximal', 'palm', 'arm')
DISTAL = dict(thumb='right_hand_thumb_rota_link2', index='right_hand_index_rota_link2', middle='right_hand_mid_link2',
              ring='right_hand_ring_link2', pinky='right_hand_pinky_link2')
PALM = 'right_hand_link'
NEXT_PHASE = dict(correct='close', close='lift', lift='hold', hold='done')


def part_of(name: str) -> str:
    for p, n in DISTAL.items():
        if name == n:
            return p
    if name == PALM:
        return 'palm'
    if name.startswith('right_hand_'):
        return 'proximal'
    return 'arm'


def split_forces(a, b, valid, force_a, obj, part_idx):
    """Contact arrays (E, K) / (E, K, 3) from get_contacts; part_idx: robot link idx -> index into PARTS.
    Returns mag (E, n_parts), fz (E, n_parts): force magnitudes and upward force on the object per part."""
    E = a.shape[0]
    mag = np.zeros((E, len(PARTS)))
    fz = np.zeros((E, len(PARTS)))
    on_obj = np.where((a == obj)[..., None], force_a, -force_a)
    other = np.where(a == obj, b, a)
    m_obj = valid & ((a == obj) | (b == obj))
    n = np.linalg.norm(force_a, axis=-1)
    for link, k in part_idx.items():
        m = m_obj & (other == link)
        mag[:, k] += np.where(m, n, 0.).sum(1)
        fz[:, k] += np.where(m, on_obj[..., 2], 0.).sum(1)
    return mag, fz


class Recorder:
    """Wraps sc.finger_contacts: every call also reads the per-part forces, labelled by the episode's phase."""

    def __init__(self, sc):
        from risk_mvp.scene import cpu
        self.sc, self.cpu = sc, cpu
        self.part_idx = {l.idx: PARTS.index(part_of(l.name)) for l in sc.robot.links}
        self.phase = 'pre'
        self.close_end = None
        self.hold = []
        orig = sc.finger_contacts

        def wrapped():
            out = orig()
            if self.phase in ('close', 'hold'):
                c = sc.robot.get_contacts(is_padded=True)
                mag, fz = split_forces(cpu(c['link_a']).astype(int), cpu(c['link_b']).astype(int),
                                       cpu(c['valid_mask']).astype(bool), cpu(c['force_a']), sc.obj_link, self.part_idx)
                if self.phase == 'close':
                    self.close_end = (mag, fz)
                else:
                    self.hold.append((mag, fz))
            return out
        sc.finger_contacts = wrapped

    def phase_end(self, ph):
        if ph in NEXT_PHASE:
            self.phase = NEXT_PHASE[ph]

    def take(self, envs):
        """Per env of this episode: close-end and hold-mean |F|, Fz per part; resets for the next episode."""
        res = {}
        hm = np.mean([h[0] for h in self.hold], 0) if self.hold else None
        hz = np.mean([h[1] for h in self.hold], 0) if self.hold else None
        for e in envs:
            d = {}
            if self.close_end is not None:
                d['close'] = dict(mag=_parts(self.close_end[0][e]), fz=_parts(self.close_end[1][e]))
            if hm is not None:
                d['hold'] = dict(mag=_parts(hm[e]), fz=_parts(hz[e]))
            res[e] = d
        self.phase, self.close_end, self.hold = 'pre', None, []
        return res


def _parts(v):
    return {p: round(float(x), 4) for p, x in zip(PARTS, v)}


def grasp_type(plan: dict) -> str:
    free = plan.get('hand_open') is not None or plan.get('hand_close') is not None
    return f"{plan['finger_set']}{'_free' if free else ''}"


def cmd_run(a):
    from risk_mvp.frontend import api, x5, harness as H
    from risk_mvp.grasp import library as L
    x5.install(a.review)
    policy = H.load_policy(a.policy)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    objects = a.objects or list(H.SPLITS['train'])
    bad = [o for o in objects if o not in H.SPLITS['train']]
    if bad:
        sys.exit(f'training objects only: {bad}')
    rows_all = []
    for oid in objects:
        t0 = time.time()
        lays = H.layouts(oid, a.layouts, a.seed)
        runner = H.SimRunner(oid, lays, backend=a.backend, hold='sufficient', hold_k=a.hold_k)
        rec = Recorder(runner.sc)
        plans = {}
        for l in lays:
            e = l['layout']
            obs = api.observe(runner.centers[e], L.world_verts(runner.hull, l['yaw_deg']),
                              H.rng_for(a.seed, oid, e, 'obs', 0), attempt=0)
            p, err = api.validate(policy.plan(obs))
            if p is not None:
                p['center_meas'] = obs['center']
                plans[e] = p
        forces = {}

        def hook(fs, envs, ph):
            rec.phase_end(ph)
            if ph == 'hold':
                forces.update(rec.take(envs))
        rows = runner.run(plans, on_phase_end=hook) if plans else {}
        mass = runner.sc.mass_kg
        for e in sorted(plans):
            rows_all.append(dict(object=oid, layout=e, grasp=grasp_type(plans[e]),
                                 press=list(plans[e].get('press') or L.FINGER_SETS[plans[e]['finger_set']]['fingers']),
                                 outcome=H.outcome_of(rows[e]),
                                 weight_N=round(float(lays[e]['mass_factor']*mass*9.81), 4), **forces.get(e, {})))
        held = sum(r['outcome'] == 'held' for r in rows_all if r['object'] == oid)
        print(f'{oid}: held {held}/{len(plans)}  ({time.time()-t0:.0f} s)', flush=True)
        del runner
    (out/'load.json').write_text(json.dumps(dict(policy=str(a.policy), seed=a.seed, hold_k=a.hold_k,
                                                 layouts=a.layouts, rows=rows_all), indent=1)+'\n')
    print('WROTE', out/'load.json')


DROPPED = ('lost_close', 'lost_lift', 'lost_hold')
GROUPS = dict(press='thumb+index+middle tips', ringpinky='ring+pinky tips', proximal='proximal links', palm='palm')


def _grouped(d: dict, press) -> dict:
    """Part dict -> the report's four groups (the pressing tips are the plan's pressing fingers; a non-pressing
    thumb/index/middle tip, e.g. the middle of a pinch, counts with proximal as an unmeasured part)."""
    g = dict(press=sum(d[f] for f in press), ringpinky=d['ring']+d['pinky'], palm=d['palm'],
             proximal=d['proximal']+d['arm']+sum(d[f] for f in ('thumb', 'index', 'middle') if f not in press))
    return g


def shares(rows, key, phase):
    """Mean per-grasp share of each group in |F| (key='mag') or Fz (key='fz', of the summed upward force)."""
    acc = defaultdict(list)
    for r in rows:
        if phase not in r:
            continue
        g = _grouped(r[phase][key], r['press'])
        tot = sum(max(v, 0.) for v in g.values()) if key == 'fz' else sum(g.values())
        if tot <= 1e-6:
            continue
        for k, v in g.items():
            acc[k].append((max(v, 0.) if key == 'fz' else v)/tot)
    return {k: float(np.mean(v)) for k, v in acc.items()}, len(next(iter(acc.values()), []))


def cmd_report(a):
    out = Path(a.out)
    d = json.loads((out/'load.json').read_text())
    rows = d['rows']
    L = [f"# 力落在哪里（{d['policy'].split('/')[-1]}，种子 {d['seed']}，k={d['hold_k']}，首次尝试）", '',
         '每格是平均占比：|F| = 接触力大小之和；Fz = 向上托起物体的力。施力指尖 = 计划里施力的手指（被测、被力控）。', '']
    hdr = '| {} | n | ' + ' | '.join(f'{v} |F|' for v in GROUPS.values()) + ' | ' + \
          ' | '.join(f'{v} Fz' for v in GROUPS.values()) + ' |'
    sep = '|' + '---|'*(2+2*len(GROUPS))

    def line(name, rs, phase):
        m, n = shares(rs, 'mag', phase)
        z, _ = shares(rs, 'fz', phase)
        if not n:
            return None
        return f'| {name} | {n} | ' + ' | '.join(f"{m.get(k, 0):.0%}" for k in GROUPS) + ' | ' + \
               ' | '.join(f"{z.get(k, 0):.0%}" for k in GROUPS) + ' |'
    summary = {}
    for title, sel, phase in (('拿住的抓取，保持阶段平均', ('held',), 'hold'),
                              ('拿住的抓取，合拢结束时', ('held',), 'close'),
                              ('掉了的抓取（合拢、抬起或保持时掉），合拢结束时', DROPPED, 'close')):
        rs = [r for r in rows if r['outcome'] in sel]
        L += [f'## {title}', '', '### 按抓法', '', hdr.format('抓法'), sep]
        for gt in sorted({r['grasp'] for r in rs}):
            s = line(gt, [r for r in rs if r['grasp'] == gt], phase)
            if s:
                L.append(s)
        s = line('全部', rs, phase)
        if s:
            L.append(s)
        L += ['', '### 按物体', '', hdr.format('物体'), sep]
        for o in sorted({r['object'] for r in rs}):
            s = line(o, [r for r in rs if r['object'] == o], phase)
            if s:
                L.append(s)
        L.append('')
        summary[f'{sel[0]}_{phase}'] = {gt: shares([r for r in rs if r['grasp'] == gt], 'mag', phase)[0]
                        for gt in sorted({r['grasp'] for r in rs})}
    held = [r for r in rows if r['outcome'] == 'held' and 'hold' in r]
    if held:
        unm = []
        for r in held:
            g = _grouped(r['hold']['mag'], r['press'])
            tot = sum(g.values())
            if tot > 1e-6:
                unm.append((g['palm']+g['proximal']+g['ringpinky'])/tot)
        unm = np.array(unm)
        L += ['## 拿住的抓取里，没被测量的部位（手掌 + 手指中段 + 无名指小指）占比的分布', '',
              f'- 中位数 {np.median(unm):.0%}；超过一半的抓取占 {np.mean(unm > .5):.0%}；超过 80% 的占 {np.mean(unm > .8):.0%}', '']
        ratio = [sum(r['hold']['fz'].values())/r['weight_N'] for r in held if r.get('weight_N')]
        if ratio:
            L += ['## 检查：拿住时向上的合力 / 物体重量（应接近 1）', '',
                  f'- 中位数 {np.median(ratio):.2f}（10%–90%：{np.percentile(ratio, 10):.2f}–{np.percentile(ratio, 90):.2f}）', '']
    (out/'load.md').write_text('\n'.join(L)+'\n')
    (out/'load_summary.json').write_text(json.dumps(summary, indent=1)+'\n')
    print('WROTE', out/'load.md')


def main(argv=None):
    from risk_mvp.frontend import x5
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--policy', default=str(ROOT/'risk_mvp/frontend/policies/agent_AA.py'))
    r.add_argument('--objects', nargs='*', default=None, help='default: every training object')
    r.add_argument('--layouts', type=int, default=24)
    r.add_argument('--seed', type=int, default=7)
    r.add_argument('--hold-k', type=float, default=8.)
    r.add_argument('--review', type=Path, default=x5.REVIEW)
    r.add_argument('--backend', default='gpu')
    r.add_argument('--out', required=True)
    p = sub.add_parser('report')
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    dict(run=cmd_run, report=cmd_report)[a.cmd](a)


if __name__ == '__main__':
    main()
