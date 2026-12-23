"""The force a grasp needs, as the lower bound of the allocator (between "does not slip" and "does not break").

slip_reflex 'moduleB_fb_q' keeps every pressing finger between the belief's 10 % and 20 % quantiles of the damage
threshold. The lower bound then says what may break the object, not what holds it. Here it is the needed force:
  need     thumb force (N) = k x mass estimate x g / MU_NOM, at least NEED_MIN_N; the other pressing fingers at the
           plan's force ratio, as in moduleB_fb_q. k: one number for two-finger grasps, one for three-finger ones.
  cap      unchanged: the belief's 20 % quantile. need > cap: the cap is used and the grasp is marked over_cap
           (no force is known to be both enough and safe).
  above    unchanged: the allocator adds force between the two where the real contacts need it.
fit learns k from grasps of the training objects at the fixed force levels (the ForceBelief data of censor_c), from
held / dropped only: for one layout, the lowest level that held right after a level that dropped, over the nominal
m g / MU_NOM (the true mass factor and friction of a layout are not used: the robot does not know them). k is a
quantile of these, every object with the same weight. The quantile is the one of QUANTILES with the most held minus
broke when each training object's k comes from the others only (outcomes between two levels: interpolated).
Layouts that no level held are a matter of the grasp, not of the force, and are left out (counted).

  python risk_mvp/frontend/need_force.py fit --data $C/data --props $C/props/translator.json --out $N/need.json
  python risk_mvp/frontend/need_force.py run --need $N/need.json -- run --policy $POL --split d52_test --damage \\
         --hold moduleB_fb_q --astra $C/props/translator.json --out $N/need_test
  ... run --need $N/need.json --fixed $C/props/translator.json -- run ... --damage --out ...   (no --hold / --astra)
      min(need, cap) for the whole grasp without the allocator: what the allocator itself adds
All 52 objects are installed (dataset52.install: the current damage ranges).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

G, MU_NOM = 9.81, .8               # MU_NOM: the middle of the layouts' friction range (harness.MU)
NEED_MIN_N = .25                   # the lowest level of the data; nothing is known below it
QUANTILES = (.5, .6, .7, .8, .9, .95)
MIN_OBJECTS = 3                    # fewer objects with this number of fingers: k from all objects


# ---------------------------------------------------------------- data
def load_levels(data: Path) -> dict:
    """{object: {'n': pressing fingers, 'layouts': {layout: {level N: 'held' / 'broke' / 'dropped'}}}}. The number of
    fingers is the most common one of the object's grasps; layouts grasped with another number are left out."""
    raw = {}
    for d in sorted(p for p in Path(data).iterdir() if (p/'results.json').exists()):
        level = float(json.loads((d/'level.json').read_text())['level'])
        for r in json.loads((d/'results.json').read_text())['records']:
            if not r['attempts'] or 'plan' not in r['attempts'][-1]:
                continue
            o = r['final'] if r['final'] in ('held', 'broke') else 'dropped'
            raw.setdefault(r['object'], []).append((len(r['attempts'][-1]['plan']['press']), r['layout'], level, o))
    out = {}
    for oid, rows in raw.items():
        ns = [n for n, *_ in rows]
        n = max(sorted(set(ns)), key=ns.count)
        lays = {}
        for m, lay, level, o in rows:
            if m == n:
                lays.setdefault(lay, {})[level] = o
        out[oid] = dict(n=n, layouts=lays)
    return out


def needed(levels: dict):
    """The lowest level that held directly after one that dropped; None if no level held, or it was the lowest one,
    or the level below broke."""
    ls = sorted(levels)
    for i, l in enumerate(ls):
        if levels[l] == 'held':
            return l if i and levels[ls[i-1]] == 'dropped' else None
    return None


def rates_at(layouts: dict, force: float) -> tuple:
    """(held, broke) rates at a thumb force, linear in log force between the two nearest levels."""
    held, broke = [], []
    for lv in layouts.values():
        ls = sorted(lv)
        x = np.interp(np.log(force), np.log(ls), np.arange(len(ls)))
        i = min(int(x), len(ls)-2) if len(ls) > 1 else 0
        w = {ls[i]: 1-(x-i)}
        if len(ls) > 1:
            w[ls[i+1]] = x-i
        held.append(sum(v for l, v in w.items() if lv[l] == 'held'))
        broke.append(sum(v for l, v in w.items() if lv[l] == 'broke'))
    return float(np.mean(held)), float(np.mean(broke))


# ---------------------------------------------------------------- fit
def quantile(ratios: dict, q: float, objects) -> float:
    """The q-quantile of the objects' ratios, every object with total weight 1."""
    v = sorted((r, 1/len(ratios[o])) for o in objects for r in ratios[o])
    c, total = 0., sum(w for _, w in v)
    for r, w in v:
        c += w
        if c >= q*total-1e-9:
            return float(r)
    return float(v[-1][0])


def factor(ratios: dict, fingers: dict, q: float, n: int, leave=None) -> float:
    ids = [o for o in ratios if ratios[o] and o != leave]
    same = [o for o in ids if fingers[o] == n]
    return quantile(ratios, q, same if len(same) >= MIN_OBJECTS else ids)


def need_N(k: float, mass_kg: float) -> float:
    return max(NEED_MIN_N, k*mass_kg*G/MU_NOM)


def cap_N(prop: dict) -> float:
    from risk_mvp.frontend import slip_reflex as S
    return min(S.FMAX_N, S.belief_quantile(prop['safe_force_N'], float(prop.get('sigma_log', S.SIGMA)), S.Q_CAP))


def fit(data: dict, props: dict) -> dict:
    """data: load_levels; props: {object: mass_kg, safe_force_N, sigma_log} (the translator's)."""
    fingers = {o: d['n'] for o, d in data.items()}
    ratios = {}
    for o, d in data.items():
        lv = [needed(x) for x in d['layouts'].values()]
        ratios[o] = [x/(props[o]['mass_kg']*G/MU_NOM) for x in lv if x is not None]
    if sum(bool(v) for v in ratios.values()) < 2:
        raise SystemExit('fewer than two objects with a needed force')
    table = []
    for q in QUANTILES:
        rows = {}
        for o, d in data.items():
            need = need_N(factor(ratios, fingers, q, fingers[o], leave=o), props[o]['mass_kg'])
            cap = cap_N(props[o])
            held, broke = rates_at(d['layouts'], min(need, cap))
            rows[o] = dict(need_N=round(need, 3), cap_N=round(cap, 3), held=round(held, 3), broke=round(broke, 3))
        table.append(dict(quantile=q, held=float(np.mean([r['held'] for r in rows.values()])),
                          broke=float(np.mean([r['broke'] for r in rows.values()])), objects=rows))
    best = max(table, key=lambda t: t['held']-t['broke'])            # the first (lowest) one on ties
    q = best['quantile']
    unheld = {o: sum('held' not in x.values() for x in d['layouts'].values()) for o, d in data.items()}
    return dict(k={str(n): round(factor(ratios, fingers, q, n), 4) for n in (2, 3)}, quantile=q, mu_nom=MU_NOM,
                objects={o: dict(fingers=fingers[o], n_need=len(ratios[o]), never_held=unheld[o],
                                 median_ratio=round(float(np.median(ratios[o])), 3) if ratios[o] else None)
                         for o in data}, leave_one_out=table)


def cmd_fit(a):
    data, props = load_levels(a.data), json.loads(a.props.read_text())
    r = fit(data, props)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1, ensure_ascii=False)+'\n')
    for t in r['leave_one_out']:
        print(f"quantile {t['quantile']:.2f}: held {t['held']:.1%}, broke {t['broke']:.1%} (each object left out)")
    print(f"k {r['k']} at quantile {r['quantile']}; WROTE {a.out}")


# ---------------------------------------------------------------- run
def need_loop(need: dict):
    """slip_reflex.FBLoop whose quantile modes start from the needed force instead of the belief's 10 % quantile."""
    from risk_mvp.frontend import slip_reflex as S

    class NeedLoop(S.FBLoop):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.need = None
            if not self.q:
                return
            ratio = self.base_floor/self.q_lo
            self.need = need_N(need['k'][str(len(self.fingers))], self.mass_hat)
            self.q_lo = min(self.need, self.q_hi)        # q_hi: FBLoop's cap, unchanged
            self.base_floor = self.q_lo*ratio
            for i, f in enumerate(self.fingers):
                self.targets[f][:] = self.base_floor[:, i]
                self.start[:, i] = self.base_floor[:, i]

        def summary(self, e) -> dict:
            r = super().summary(e)
            if self.need is not None:
                r.update(need_N=round(self.need, 3), over_cap=bool(self.need > self.q_hi))
            return r
    return NeedLoop


def fixed_hold(need: dict, props: dict):
    """harness.hold_forces: min(need, cap) on the thumb, the other pressing fingers at the finger set's ratio."""
    from risk_mvp.frontend import censor_c as C
    from risk_mvp.grasp import library as L

    def hold(forces, finger_set, mass_kg, mu, k=None):   # the true mass and friction are not used
        p = props[C.CURRENT['oid']]
        t = min(need_N(need['k'][str(len(forces))], p['mass_kg']), cap_N(p))
        default = L.press_targets(finger_set, ('thumb', 'index', 'middle'))
        return {f: round(float(t)*default[f]/default['thumb'], 3) for f in forces}
    return hold


def cmd_run(a):
    from risk_mvp.frontend import censor_c as C, dataset52, eval_stages, harness as H, slip_reflex as S
    need = json.loads(a.need.read_text())
    rest = a.rest[1:] if a.rest[:1] == ['--'] else a.rest
    if a.fixed is None and 'moduleB_fb_q' not in rest:
        sys.exit('--hold moduleB_fb_q is needed (or --fixed <props.json>)')
    if a.fixed is not None and '--hold' in rest:
        sys.exit('--fixed sets the force itself: leave --hold out')
    dataset52.install()
    C.install_sustained()
    if a.fixed is None:
        S.FBLoop = need_loop(need)
    else:
        C.install_fixed({})                              # keeps C.CURRENT['oid']; its forces are replaced here
        H.hold_forces = fixed_hold(need, json.loads(a.fixed.read_text()))
    sys.argv = ['eval_stages.py']+rest
    eval_stages.main()
    if '--out' in rest:
        (Path(rest[rest.index('--out')+1])/'need_used.json').write_text(json.dumps(
            dict(k=need['k'], quantile=need['quantile'], fixed=str(a.fixed) if a.fixed else None))+'\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit')
    f.add_argument('--data', type=Path, required=True, help='the level runs (censor_c run --level) of the training objects')
    f.add_argument('--props', type=Path, required=True)
    f.add_argument('--out', type=Path, required=True)
    r = sub.add_parser('run')
    r.add_argument('--need', type=Path, required=True)
    r.add_argument('--fixed', type=Path, default=None, help='props.json: the force without the allocator')
    r.add_argument('rest', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    dict(fit=cmd_fit, run=cmd_run)[a.cmd](a)


if __name__ == '__main__':
    main()
