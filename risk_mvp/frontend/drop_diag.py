"""Task 2026-12-14-grasp-AB (diagnosis): why do grasps of the AA program drop the object?

For each object, the first attempt of every layout (the same layouts as the evaluation: split seed, 24 layouts),
with the evaluation's force rule (hold='sufficient', k = --hold-k), recording:
  at the end of the close  every pressing finger's contact point and normal in the object frame (bounding-box
                           centre), its normal force, and whether it touches;
  close end .. hold         (SimRunner trace) the pressing fingers' normal force, the object pose in the wrist frame.
and from these, per layout:
  force_ratio   per finger: mean normal force over the last RAMP ticks of the close / the force asked for
  contact       height of each contact (object frame, -1 bottom .. +1 top of the object), distance from the
                vertical axis through the centre (mm), opposition (-cos of the angle between the thumb's normal
                and the mean of the other pressing fingers' normals: 1 = exactly opposed)
  motion        object translation (mm) and rotation (deg) in the wrist frame from lift start to the first tick a
                pressing finger loses contact (or the end), and which finger lost first
  cause         for a grasp that touched with every pressing finger at the end of the close but did not hold:
                  force_short  a finger reached < FORCE_SHORT of its force
                  rotated      the object turned >= ROT_DEG before contact was lost
                  slid         it moved >= SLIDE_MM without turning
                  other
                otherwise the evaluator's outcome (table, pre_touch, never_touched, lost_close ...).

  python risk_mvp/frontend/drop_diag.py run --policy risk_mvp/frontend/policies/agent_AA.py --objects ... \
         --seed 7 --hold-k 8 --out $D/k8          (the coding agent of task AC: --seed 0 or 1)
  python risk_mvp/frontend/drop_diag.py report --out $D k8=$D/k8 k32=$D/k32

Training objects only (the held-out objects are not diagnosed: what is learned here steers the next program).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FORCE_SHORT = .7
ROT_DEG = 10.
SLIDE_MM = 5.
RAMP = 10                      # close ticks averaged for the reached force
OBJECTS = ('new_12', 'bread_kaiser_rigid', 'new_06', 'new_28', 'new_04', 'new_19', 'new_22', 'bread_braid_rigid',
           'bread_cinnamon_roll_rigid')


def _angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1., 1.))))


def analyse(oid, e, row, plan, cap, trace, hull_obj) -> dict:
    """One layout's diagnosis (see the module docstring)."""
    from risk_mvp.frontend import harness as H
    fingers = list(trace['fingers']) if trace else list(plan.get('press') or ())
    oc = H.outcome_of(row)
    z_lo, z_hi = hull_obj[:, 2].min(), hull_obj[:, 2].max()
    d = dict(object=oid, layout=e, outcome=oc, finger_set=plan['finger_set'], fingers=fingers,
             forces_asked={f: round(float(row['forces_used'][f]), 3) for f in fingers},
             lift_mm=round(row['lift_m']*1000, 1), first_loss=row.get('first_loss'),
             hand_free=plan.get('hand_close') is not None, aperture=float(plan.get('aperture', 0.)))
    touch = {f: bool(cap['touch'][f][e]) for f in fingers} if cap is not None else {}
    d['touch_close_end'] = touch
    if cap is not None:
        pts = {f: np.asarray(cap['point_obj'][f][e], float) for f in fingers if touch.get(f)}
        nrm = {f: np.asarray(cap['normal_obj'][f][e], float) for f in fingers if touch.get(f)}
        d['contact'] = {f: dict(point_mm=(p*1000).round(1).tolist(),
                                height=round(float(2*(p[2]-z_lo)/(z_hi-z_lo)-1), 3),
                                axis_mm=round(float(np.linalg.norm(p[:2])*1000), 1),
                                normal=np.round(nrm[f], 3).tolist()) for f, p in pts.items()}
        others = [nrm[f] for f in fingers if f != 'thumb' and f in nrm]
        if 'thumb' in nrm and others:
            m = np.mean(others, 0)
            d['opposition'] = round(float(-nrm['thumb']@m/(np.linalg.norm(m)*np.linalg.norm(nrm['thumb'])+1e-9)), 3)
    if trace:
        ph = np.asarray(trace['phase'])
        fn, has = np.asarray(trace['fn'], float), np.asarray(trace['has'], bool)
        close = np.flatnonzero(ph == 'close')
        lift = np.flatnonzero(ph == 'lift')
        if len(close):
            reached = fn[close[-RAMP:]].mean(0)
            d['force_reached'] = {f: round(float(reached[i]), 3) for i, f in enumerate(fingers)}
            d['force_ratio'] = {f: round(float(reached[i]/max(d['forces_asked'][f], 1e-6)), 3)
                                for i, f in enumerate(fingers)}
        if len(lift):
            t0 = lift[0]
            lost = [t for t in range(t0, len(ph)) if not has[t].all()]
            t1 = lost[0] if lost else len(ph)-1
            p, R = np.asarray(trace['rel_pos'], float), np.asarray(trace['rel_R'], float)
            d['motion'] = dict(trans_mm=round(float(np.linalg.norm(p[t1]-p[t0])*1000), 1),
                               rot_deg=round(_angle_deg(R[t0].T@R[t1]), 1),
                               lost_tick=None if not lost else int(t1-t0), lost_phase=None if not lost else str(ph[t1]),
                               lost_fingers=[] if not lost else [f for i, f in enumerate(fingers) if not has[t1, i]])
    if oc == 'held':
        d['cause'] = 'held'
    elif touch and all(touch.values()) and 'force_ratio' in d and 'motion' in d:
        if min(d['force_ratio'].values()) < FORCE_SHORT:
            d['cause'] = 'force_short'
        elif d['motion']['rot_deg'] >= ROT_DEG:
            d['cause'] = 'rotated'
        elif d['motion']['trans_mm'] >= SLIDE_MM:
            d['cause'] = 'slid'
        else:
            d['cause'] = 'other'
    else:
        d['cause'] = oc
    return d


def cmd_run(a):
    from risk_mvp.frontend import api, e2e, x5, harness as H
    from risk_mvp.grasp import library as L
    x5.install(a.review)
    policy = H.load_policy(a.policy)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = [o for o in a.objects if o not in H.SPLITS['train']]
    if bad:
        sys.exit(f'training objects only: {bad}')
    rows_all = []
    for oid in a.objects:
        t0 = time.time()
        lays = H.layouts(oid, a.layouts, a.seed)
        runner = H.SimRunner(oid, lays, backend=a.backend, hold='sufficient', hold_k=a.hold_k, trace=True)
        hull_obj = runner.hull                     # objects.load already centres the mesh on its bounding box
        plans = {}
        for l in lays:
            e = l['layout']
            obs = api.observe(runner.centers[e], L.world_verts(runner.hull, l['yaw_deg']),
                              H.rng_for(a.seed, oid, e, 'obs', 0), attempt=0)
            p, err = api.validate(policy.plan(obs))
            if p is not None:
                p['center_meas'] = obs['center']
                plans[e] = p
        caps = []

        def hook(fs, envs, phase):
            if phase == 'close':
                caps.append((set(envs), e2e.capture(runner.sc)))
        rows = runner.run(plans, on_phase_end=hook) if plans else {}
        res = []
        for e in sorted(plans):
            cap = next((c for envs, c in caps if e in envs), None)
            res.append(analyse(oid, e, rows[e], plans[e], cap, runner.traces.get(e), hull_obj))
        rows_all += res
        with open(out/f'{oid}_traces.pkl', 'wb') as f:
            pickle.dump(dict(traces=runner.traces, hull_obj=hull_obj), f)
        c = Counter(r['cause'] for r in res)
        print(f'{oid}: {dict(c.most_common())}  ({time.time()-t0:.0f} s)', flush=True)
        del runner
    (out/'diag.json').write_text(json.dumps(dict(policy=str(a.policy), seed=a.seed, hold_k=a.hold_k,
                                                 layouts=a.layouts, rows=rows_all), indent=1)+'\n')
    print('WROTE', out/'diag.json')


def _rows(d):
    return json.loads((Path(d)/'diag.json').read_text())['rows']


def cmd_report(a):
    """diag.md: per run and object, held / causes, force reached, contact heights and opposition of held vs failed
    grasps; contacts_<object>.png: contact points (side views) coloured by cause."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = dict(r.split('=', 1) for r in a.runs)
    data = {k: _rows(v) for k, v in runs.items()}
    causes = ('held', 'force_short', 'rotated', 'slid', 'other')
    lines = ['# 掉落诊断（第一次尝试）', '',
             f'力不足 = 有手指压到的力 < {FORCE_SHORT:.0%} 目标；转出 = 掉之前物体相对手腕转了 ≥ {ROT_DEG:g}°；'
             f'滑出 = 移动 ≥ {SLIDE_MM:g} mm 但没转。其余按评价器结果（撞桌、没碰到、合拢时掉等）。', '']
    objs = list(dict.fromkeys(r['object'] for rs in data.values() for r in rs))
    for k, rs in data.items():
        lines += [f'## {k}', '', '| 物体 | n | 拿住 | 力不足 | 转出 | 滑出 | 其他 | 其余结果 |', '|---|---|---|---|---|---|---|---|']
        for o in objs:
            ro = [r for r in rs if r['object'] == o]
            c = Counter(r['cause'] for r in ro)
            rest = ', '.join(f'{x} {n}' for x, n in c.most_common() if x not in causes)
            lines.append(f'| {o} | {len(ro)} | ' + ' | '.join(str(c.get(x, 0)) for x in causes) + f' | {rest} |')
        lines += ['', '| 物体 | 组 | n | 力达到比例（最小手指，中位数） | 接触高度 拇指/其他（中位数） | 离中轴 mm（中位数） | 对向（中位数） | 转角° | 平移 mm |',
                  '|---|---|---|---|---|---|---|---|---|']
        for o in objs:
            for grp, sel in (('拿住', lambda r: r['cause'] == 'held'),
                             ('掉落', lambda r: r['cause'] in ('force_short', 'rotated', 'slid', 'other'))):
                ro = [r for r in rs if r['object'] == o and sel(r)]
                if not ro:
                    continue

                def med(xs):
                    xs = [x for x in xs if x is not None]
                    return f'{np.median(xs):.2f}' if xs else '–'
                fr = med([min(r['force_ratio'].values()) for r in ro if r.get('force_ratio')])
                ht = med([r['contact']['thumb']['height'] for r in ro if 'thumb' in r.get('contact', {})])
                ho = med([np.mean([v['height'] for f, v in r['contact'].items() if f != 'thumb'])
                          for r in ro if len(r.get('contact', {})) > 1])
                ax = med([np.mean([v['axis_mm'] for v in r['contact'].values()]) for r in ro if r.get('contact')])
                op = med([r.get('opposition') for r in ro])
                rot = med([r['motion']['rot_deg'] for r in ro if 'motion' in r])
                tr = med([r['motion']['trans_mm'] for r in ro if 'motion' in r])
                lines.append(f'| {o} | {grp} | {len(ro)} | {fr} | {ht} / {ho} | {ax} | {op} | {rot} | {tr} |')
        lines.append('')
    if len(data) > 1:
        lines += ['## 加力前后拿住率（第一次尝试）', '', '| 物体 | ' + ' | '.join(data) + ' |',
                  '|---|' + '---|'*len(data)]
        for o in objs:
            cells = []
            for rs in data.values():
                ro = [r for r in rs if r['object'] == o]
                cells.append(f'{sum(r["cause"] == "held" for r in ro)}/{len(ro)}')
            lines.append(f'| {o} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    (out/'diag.md').write_text('\n'.join(lines)+'\n')
    k0, d0 = next(iter(runs.items()))
    rs = data[k0]
    colors = dict(held='tab:green', force_short='tab:orange', rotated='tab:red', slid='tab:purple', other='tab:gray')
    mark = dict(thumb='o', index='^', middle='s')
    for o in objs:
        pk = Path(d0)/f'{o}_traces.pkl'
        hull = pickle.loads(pk.read_bytes())['hull_obj'] if pk.exists() else None
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        for ax, (i, j, name) in zip(axs, ((0, 2, 'x-z'), (1, 2, 'y-z'), (0, 1, 'x-y (top)'))):
            if hull is not None:
                ax.scatter(hull[:, i]*1000, hull[:, j]*1000, s=2, c='0.8')
            for r in rs:
                if r['object'] != o or r['cause'] not in colors:
                    continue
                for f, v in r.get('contact', {}).items():
                    ax.scatter(v['point_mm'][i], v['point_mm'][j], c=colors[r['cause']], marker=mark.get(f, 'x'),
                               s=28, alpha=.8)
            ax.set_title(name)
            ax.set_aspect('equal')
        for c, col in colors.items():
            axs[0].scatter([], [], c=col, label=c)
        for f, m in mark.items():
            axs[0].scatter([], [], c='k', marker=m, label=f)
        axs[0].legend(fontsize=8)
        fig.suptitle(f'{o} ({k0}): contacts at the end of the close, by cause (mm, object frame)')
        fig.tight_layout()
        fig.savefig(out/f'contacts_{o}.png', dpi=110)
        plt.close(fig)
    print('WROTE', out/'diag.md')


def main(argv=None):
    from risk_mvp.frontend import x5
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--policy', default=str(ROOT/'risk_mvp/frontend/policies/agent_AA.py'))
    r.add_argument('--objects', nargs='+', default=list(OBJECTS))
    r.add_argument('--layouts', type=int, default=24)
    r.add_argument('--seed', type=int, default=0, help='layout seed (the coding agent: 0 or 1; task scripts: 7)')
    r.add_argument('--hold-k', type=float, default=8.)
    r.add_argument('--review', type=Path, default=x5.REVIEW)
    r.add_argument('--backend', default='gpu')
    r.add_argument('--out', required=True)
    p = sub.add_parser('report')
    p.add_argument('--out', required=True)
    p.add_argument('runs', nargs='+', help='label=run dir (the first one is plotted)')
    a = ap.parse_args(argv)
    dict(run=cmd_run, report=cmd_report)[a.cmd](a)


if __name__ == '__main__':
    main()
