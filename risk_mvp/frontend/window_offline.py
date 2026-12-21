"""Offline estimate (user, 2026-12-21): pick each object's thumb force inside a "force window" learned from grasp
outcomes, scored on the censor-D data, no simulation.

Data: censor-D's data collection ran every training object's 24 layouts (same seed, so the same layouts) at 8 fixed
thumb forces LEVELS (the other fingers at the plan's ratio). So for every (object, layout) the outcome at each level is
known, and any rule that picks one force per object is scored exactly at the nearest level (log scale).

Two censored log-normal thresholds per object, learned from outcomes:
  hold need  H (the thumb force below which the grasp drops): held at F -> H <= F; dropped (lost_*, no_lift) -> H > F;
             broke / never touched / table: no information. log H = a + b log(mass) + c [pinch] + d log(max extent),
             common sigma, fitted by censored maximum likelihood on the OTHER objects (leave one object out): the force
             on an object is chosen before any grasp of it, as on a new object.
  damage     D: the translator's belief (censor-D props/translator.json: median, sigma_log; trained on all 12 training
             objects, in-sample), or 'grade' (a censored log-normal per Astra grade, leave one object out).
Force: the level maximising P(H <= F) x P(D > F) (thumb = the largest finger force, so the damage is judged on it).

Rules compared (each object's 24 layouts at the chosen level; 9 rigid training objects, the 3 soft ones listed apart):
  oracle        the best level per object (an upper bound, it sees the outcomes)
  grade_table   0.5 / 2 / 8 N by Astra's grade (censor-C/D's grade table)
  hold_only     the level maximising P(H <= F) x 1: hold need only, no damage belief
  window        hold need (LOO) x translator damage
  window_grade  hold need (LOO) x grade damage (LOO)
  safe_max      the largest level whose damage probability under the translator is <= SAFE_Q (no hold model:
                grip as hard as the belief allows)
  safe_max_loo  the same with a leave-one-object-out damage model standing in for a translator that has not seen the
                object: censored log-normal, log D = grade one-hot + log mass + log max extent (fitted on the others)
  python risk_mvp/frontend/window_offline.py --data tmp-censor-results/censor_D --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LEVELS = (.25, .5, 1., 2., 4., 8., 16., 32.)
DROP = ('lost_hold', 'lost_lift', 'lost_close', 'no_lift')
GRADE_TABLE_N = dict(fragile=.5, normal=2., strong=8.)
SAFE_Q = .1
PINCH = ('ph_banana', 'ph_cookie', 'ph_crisps', 'ph_pencil_case', 'ph_sponge')     # agent_AO's pinches (task AO)


def load(data: Path) -> dict:
    """{oid: {level: [final outcome per layout, in layout order]}}."""
    out = {}
    for lv in LEVELS:
        p = Path(data)/'data'/f'L{lv:g}'/'results.json'
        for x in sorted(json.loads(p.read_text())['records'], key=lambda x: x['layout']):
            out.setdefault(x['object'], {}).setdefault(lv, []).append(x['final'])
    return out


def features(oid: str, objs: dict) -> np.ndarray:
    e = objs[oid]
    return np.array([1., np.log(e['mass_g']/1000), float(oid in PINCH), np.log(max(e['bbox_mm'])/1000)])


def _ncdf(z):
    from math import erf
    return 0.5*(1+np.vectorize(erf)(np.asarray(z, float)/np.sqrt(2)))


def censored_fit(X: np.ndarray, lo: np.ndarray, hi: np.ndarray, ridge: float = 1e-2):
    """log T = X w + sigma eps; each row says lo < T <= hi (log scale; -inf / inf for open). Returns (w, sigma)."""
    from scipy.optimize import minimize
    from scipy.stats import norm

    def nll(p):
        w, s = p[:-1], np.exp(p[-1])
        m = X@w
        a = norm.cdf((hi-m)/s) if True else None
        b = norm.cdf((lo-m)/s)
        return -np.sum(np.log(np.maximum(a-b, 1e-12)))+ridge*np.sum(w[1:]**2)
    p0 = np.r_[np.zeros(X.shape[1]), 0.]
    finite = np.r_[lo[np.isfinite(lo)], hi[np.isfinite(hi)]]
    p0[0] = float(np.mean(finite)) if len(finite) else 0.
    r = minimize(nll, p0, method='L-BFGS-B')
    return r.x[:-1], float(np.exp(r.x[-1]))


def hold_rows(oc: dict):
    """(lo, hi) log rows of the hold need from one object's outcomes at each level."""
    lo, hi = [], []
    for lv, outs in oc.items():
        for o in outs:
            if o == 'held':
                lo.append(-np.inf), hi.append(np.log(lv))
            elif o in DROP:
                lo.append(np.log(lv)), hi.append(np.inf)
    return np.array(lo), np.array(hi)


def damage_rows(oc: dict):
    """(lo, hi) log rows of the damage threshold: broke at F -> D <= F; held / dropped -> D > F."""
    lo, hi = [], []
    for lv, outs in oc.items():
        for o in outs:
            if o == 'broke':
                lo.append(-np.inf), hi.append(np.log(lv))
            elif o == 'held' or o in DROP:
                lo.append(np.log(lv)), hi.append(np.inf)
    return np.array(lo), np.array(hi)


def fit_hold(train: list, data: dict, objs: dict):
    X, lo, hi = [], [], []
    for o in train:
        l, h = hold_rows(data[o])
        X += [features(o, objs)]*len(l)
        lo.append(l), hi.append(h)
    return censored_fit(np.array(X), np.concatenate(lo), np.concatenate(hi))


def fit_grade(train: list, data: dict, grades: dict, grade: str):
    X, lo, hi = [], [], []
    for o in train:
        if grades[o]['grade'] != grade:
            continue
        l, h = damage_rows(data[o])
        X += [[1.]]*len(l)
        lo.append(l), hi.append(h)
    if not lo:
        return None
    w, s = censored_fit(np.array(X), np.concatenate(lo), np.concatenate(hi), ridge=0.)
    return float(w[0]), s


def damage_features(oid: str, objs: dict, grades: dict) -> np.ndarray:
    g, e = grades[oid]['grade'], objs[oid]
    return np.array([1., g == 'fragile', g == 'strong', np.log(e['mass_g']/1000), np.log(max(e['bbox_mm'])/1000)], float)


def fit_damage_loo(train: list, data: dict, objs: dict, grades: dict):
    X, lo, hi = [], [], []
    for o in train:
        l, h = damage_rows(data[o])
        X += [damage_features(o, objs, grades)]*len(l)
        lo.append(l), hi.append(h)
    return censored_fit(np.array(X), np.concatenate(lo), np.concatenate(hi))


def safe_max(p_ok, q: float = SAFE_Q) -> float:
    c = [lv for lv, p in zip(LEVELS, p_ok) if p >= 1-q]
    return max(c) if c else LEVELS[0]


def choose(p_hold, p_ok):
    s = np.asarray(p_hold)*np.asarray(p_ok)
    return LEVELS[int(np.argmax(s))]


def score(outs: list) -> dict:
    n = len(outs)
    return dict(held=sum(o == 'held' for o in outs)/n, broke=sum(o == 'broke' for o in outs)/n,
                dropped=sum(o in DROP for o in outs)/n, other=sum(o not in DROP+('held', 'broke') for o in outs)/n)


def run(data_dir: Path) -> dict:
    from risk_mvp.frontend import phone15 as P
    objs = P.phone_objects()
    data = load(data_dir)
    grades = json.loads((Path(data_dir)/'astra'/'grades.json').read_text())
    trans = json.loads((Path(data_dir)/'props'/'translator.json').read_text())
    L = np.log(np.array(LEVELS))
    out = {}
    for o in sorted(data):
        others = [x for x in data if x != o]
        w, s = fit_hold(others, data, objs)
        mu_h = float(features(o, objs)@w)
        p_hold = _ncdf((L-mu_h)/s)
        t = trans[o]
        p_ok_t = 1-_ncdf((L-np.log(t['safe_force_N'][0]))/t['sigma_log'])
        g = fit_grade(others, data, grades, grades[o]['grade'])
        p_ok_g = np.ones(len(L)) if g is None else 1-_ncdf((L-g[0])/g[1])
        wd, sd = fit_damage_loo(others, data, objs, grades)
        mu_d = float(damage_features(o, objs, grades)@wd)
        p_ok_loo = 1-_ncdf((L-mu_d)/sd)
        best = max(LEVELS, key=lambda lv: (score(data[o][lv])['held'], -lv))
        pick = dict(oracle=best, grade_table=min(LEVELS, key=lambda lv: abs(np.log(lv/GRADE_TABLE_N[grades[o]['grade']]))),
                    hold_only=choose(p_hold, np.ones(len(L))), window=choose(p_hold, p_ok_t),
                    window_grade=choose(p_hold, p_ok_g), safe_max=safe_max(p_ok_t), safe_max_loo=safe_max(p_ok_loo))
        out[o] = dict(mass_g=objs[o]['mass_g'], grade=grades[o]['grade'], pinch=o in PINCH, soft=o in P.SOFT_IDS,
                      hold_need_median_N=round(float(np.exp(mu_h)), 3), hold_sigma=round(s, 3),
                      damage_median_N=t['safe_force_N'][0], loo_damage_median_N=round(float(np.exp(mu_d)), 3),
                      grade_damage_median_N=None if g is None else round(float(np.exp(g[0])), 3),
                      picks={k: dict(level=v, **score(data[o][v])) for k, v in pick.items()},
                      levels={f'{lv:g}': score(data[o][lv]) for lv in LEVELS})
    return out


RULES = ('oracle', 'grade_table', 'hold_only', 'window', 'window_grade', 'safe_max', 'safe_max_loo')


def table(res: dict) -> str:
    pct = lambda x: f'{100*x:3.0f}%'          # noqa: E731
    lines = ['offline estimate on censor-D data (24 layouts x 8 thumb levels per object); hold need learned leave-one-object-out',
             '', 'mean over objects: held / broke / dropped']
    for name, sel in (('9 rigid', lambda r: not r['soft']), ('3 soft (simulated rigid)', lambda r: r['soft'])):
        rs = [r for r in res.values() if sel(r)]
        lines.append(f'  {name}:')
        for k in RULES:
            m = {q: np.mean([r['picks'][k][q] for r in rs]) for q in ('held', 'broke', 'dropped')}
            lines.append(f"    {k:13s} {pct(m['held'])} / {pct(m['broke'])} / {pct(m['dropped'])}")
    lines += ['', f"{'object':16s} {'g':>5s} {'grade':8s} {'need N':>6s} {'dmg N':>6s}  " +
              '  '.join(f'{k:>16s}' for k in RULES)]
    for o, r in sorted(res.items(), key=lambda kv: -kv[1]['mass_g']):
        cells = [f"{r['picks'][k]['level']:5g}N {pct(r['picks'][k]['held'])}/{pct(r['picks'][k]['broke'])}" for k in RULES]
        lines.append(f"{o:16s} {r['mass_g']:5.0f} {r['grade']:8s} {r['hold_need_median_N']:6.2f} {r['damage_median_N']:6.2f}  "
                     + '  '.join(f'{c:>16s}' for c in cells) + ('  (soft)' if r['soft'] else ''))
    lines.append('cells: chosen thumb level, held / broke of its 24 layouts')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=ROOT/'tmp-censor-results/censor_D')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    res = run(a.data)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'window_offline.json').write_text(json.dumps(res, indent=1)+'\n')
    txt = table(res)
    (a.out/'window_offline.txt').write_text(txt+'\n')
    print(txt)


if __name__ == '__main__':
    main()
