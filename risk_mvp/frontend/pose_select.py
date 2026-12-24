"""Train and test a grasp program that proposes several grasps and picks the one needing the least fingertip force.

The program (policy.py) has, besides plan() and retry():
    candidates(obs) -> [(plan, need), ...]   MIN_CANDIDATES to MAX_CANDIDATES grasps; need: the predicted largest
                                             finger force, in multiples of the object's weight (inf: cannot hold)
and plan(obs) returns the candidate with the smallest need (the first one on ties).

Force: every run here is 'tight', not 'ample'. The thumb gets max(FORCE_MIN_N, k m g / (2 mu)) from the layout's true
mass and friction, the other pressing fingers the finger set's ratio, and the plan's own forces are ignored. The
default 2 N of the usual evaluation is gone: it hides which grasp needs less force and throws light objects out of
the hand. A program is scored at every k of KS; one that needs little force still holds at the small ones. Damage is
not judged: how much force is safe is not the grasp program's business.

  dev  [--pick P] -- run ...    dataset52.py dev  with the tight force (training objects, the coding agent)
  eval [--pick P] -- run ...    dataset52.py eval with the tight force (task script)
  diag -- run ... | report ...  dataset52.py diag with the tight force
  sweep [--mode dev|eval] [--pick P] [--jobs N] -- <run arguments without --hold-k> --out DIR
                                one run per k -> DIR/k2, DIR/k4, DIR/k8, DIR/sweep.json, DIR/summary.txt
  check --policy P --obs PKL    no simulation: number of candidates, how different they are, the pick rule, time
  rank --runs DIR0 DIR1 ... --out DIR   sweeps of the same layouts with --pick 0, 1, ...: does a lower predicted
                                need go with holding at less force? best pick vs random vs the best possible
  compare --runs label=SWEEP ... --out DIR   held rates; every run against the first (bootstrap over objects)
--pick: none = the program's own plan(); 'random' = one candidate at random; 0, 1, ... = that candidate. A picked
candidate gets no retry; comparisons therefore use the first attempt.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

KS = (2, 4, 8)                     # force levels; k = 1: just enough for two exactly opposed contacts
FORCE_MIN_N = .25                  # the lowest force the finger control was tested at (censor-J)
G = 9.81
MIN_CANDIDATES, MAX_CANDIDATES = 4, 8
DIFFERENT_M, DIFFERENT_DEG = .010, 15.      # two grasps differ: wrist moved or turned more than this, or other fingers
STAGGER_S = 6.                     # two simulators starting together once read a half-written robot file


# ---------------------------------------------------------------- force
def tight_forces(forces: dict, finger_set: str, mass_kg: float, mu: float, k: float) -> dict:
    """Replaces harness.hold_forces."""
    from risk_mvp.grasp import library as L
    default = L.press_targets(finger_set, ('thumb', 'index', 'middle'))
    thumb = max(FORCE_MIN_N, k*mass_kg*G/(2*mu))
    return {f: round(float(thumb*default[f]/default['thumb']), 4) for f in forces}


# ---------------------------------------------------------------- candidates
def read_candidates(policy, obs) -> list:
    """[(plan, need)] of a program, checked."""
    out = [(p, float(n)) for p, n in policy.candidates(obs)]
    if not out:
        raise ValueError('candidates() returned nothing')
    if any(np.isnan(n) for _, n in out):
        raise ValueError('candidates(): need is NaN')
    return out


def pick_index(needs, pick: str, obs) -> int:
    if pick == 'random':                                 # from the measurement: the same for every k
        return zlib.crc32(np.asarray(obs['center'], float).round(6).tobytes()) % len(needs)
    if pick == 'best':
        return int(np.argmin(needs))
    return int(pick)


class Picker:
    """A program whose first attempt is one given candidate, without retries. log: one entry per plan() call, in the
    order of the run's records (harness.evaluate_object asks object by object, layout by layout)."""

    def __init__(self, policy, pick: str):
        self.policy, self.pick_mode, self.log = policy, pick, []

    def plan(self, obs):
        entry = dict(index=None, needs=None)
        self.log.append(entry)                           # before anything can raise, to keep the order
        c = read_candidates(self.policy, obs)
        needs = [n for _, n in c]
        entry['needs'] = [None if np.isinf(n) else round(n, 4) for n in needs]
        i = pick_index(needs, self.pick_mode, obs)
        if i >= len(c):
            raise IndexError(f'candidate {i} of {len(c)}')
        entry['index'] = i
        return c[i][0]

    def retry(self, obs, report):
        return None


def rot_deg(q1, q2) -> float:
    a, b = np.asarray(q1, float), np.asarray(q2, float)
    c = abs(a@b)/(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.degrees(2*np.arccos(np.clip(c, 0., 1.))))


def different(p, q) -> bool:
    """p, q: validated plans."""
    return bool(tuple(p['press']) != tuple(q['press']) or np.linalg.norm(p['offset']-q['offset']) > DIFFERENT_M
                or rot_deg(p['quat'], q['quat']) > DIFFERENT_DEG)


def n_distinct(plans) -> int:
    kept = []
    for p in plans:
        if all(different(p, q) for q in kept):
            kept.append(p)
    return len(kept)


def same_plan(p, q) -> bool:
    return bool(p['finger_set'] == q['finger_set'] and tuple(p['press']) == tuple(q['press'])
                and np.allclose(p['offset'], q['offset'], atol=1e-6) and rot_deg(p['quat'], q['quat']) < .01)


# ---------------------------------------------------------------- runs
def split_rest(rest) -> list:
    return list(rest[1:] if rest[:1] == ['--'] else rest)


def option(args, name):
    return args[args.index(name)+1] if name in args else None


def cmd_pass(a):
    """dev / eval / diag of dataset52.py with the tight force and, if asked, one picked candidate."""
    from risk_mvp.frontend import dataset52, harness as H
    rest, picker = split_rest(a.rest), []
    if '--hold' in rest or '--damage' in rest:
        sys.exit('the force is set here and damage is not judged: leave out --hold and --damage')
    H.hold_forces = tight_forces
    if getattr(a, 'pick', None) is not None:
        load = H.load_policy

        def load_picked(path):
            picker.append(Picker(load(path), a.pick))
            return picker[-1]
        H.load_policy = load_picked
    dataset52.main([a.cmd, '--', *rest])
    out = option(rest, '--out')
    if rest[:1] == ['run'] and out:
        (Path(out)/'force.json').write_text(json.dumps(dict(force='tight', force_min_n=FORCE_MIN_N,
                                                            pick=getattr(a, 'pick', None)))+'\n')
        if picker:
            (Path(out)/'picks.json').write_text(json.dumps(picker[-1].log)+'\n')


def load_sweep(d) -> dict:
    """{k: results.json}"""
    return {k: json.loads((Path(d)/f'k{k}'/'results.json').read_text()) for k in KS}


def held_table(runs: dict, key: str = 'final') -> dict:
    """{object: {k: held rate}}; key: 'final' (with retries) or 'first' (first attempt)."""
    out = {}
    for k, r in runs.items():
        by = {}
        for x in r['records']:
            by.setdefault(x['object'], []).append(x[key] == 'held')
        for o, v in by.items():
            out.setdefault(o, {})[k] = float(np.mean(v))
    return out


def sweep_text(runs: dict, title: str) -> str:
    t, f = held_table(runs), held_table(runs, 'first')
    rows = [title, f'{"object":28s}'+''.join(f'  k={k:<4d}' for k in KS)+'  mean   first attempt mean']

    def row(name, v, w):
        return f'{name:28s}'+''.join(f'  {v[k]:5.0%} ' for k in KS)+f'  {np.mean([v[k] for k in KS]):4.0%}   ' \
               f'{np.mean([w[k] for k in KS]):4.0%}'
    rows.append(row('ALL', {k: np.mean([v[k] for v in t.values()]) for k in KS},
                    {k: np.mean([v[k] for v in f.values()]) for k in KS}))
    rows += [row(o, t[o], f[o]) for o in sorted(t, key=lambda o: np.mean([t[o][k] for k in KS]))]
    return '\n'.join(rows)


def cmd_sweep(a):
    rest = split_rest(a.rest)
    if rest[:1] == ['run']:
        rest = rest[1:]
    out = option(rest, '--out')
    if out is None or '--hold-k' in rest:
        sys.exit('sweep needs --out DIR and sets --hold-k itself')
    i = rest.index('--out')
    rest, out = rest[:i]+rest[i+2:], Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(k):
        cmd = [sys.executable, str(Path(__file__).resolve()), a.mode, *(['--pick', a.pick] if a.pick else []), '--',
               'run', *rest, '--hold-k', str(k), '--out', str(out/f'k{k}')]
        (out/f'k{k}').mkdir(exist_ok=True)
        (out/f'k{k}'/'results.json').unlink(missing_ok=True)      # never summarise an earlier run
        with open(out/f'k{k}'/'run.log', 'w') as log:
            with lock:
                p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                time.sleep(STAGGER_S)
            return k, p.wait()
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        done = dict(ex.map(one, KS))
    bad = [k for k, c in done.items() if c or not (out/f'k{k}'/'results.json').exists()]
    if bad:
        sys.exit(f'runs failed at k = {bad}: see {out}/k*/run.log')
    runs = load_sweep(out)
    r = runs[KS[0]]
    text = sweep_text(runs, f"{r['policy']} on {r['split']} (seed {r['seed']}, {r['layouts_per_object']} layouts per "
                            f"object, tight force at k = {KS}, pick {a.pick or 'plan()'})")
    (out/'summary.txt').write_text(text+'\n')
    (out/'sweep.json').write_text(json.dumps(dict(ks=KS, pick=a.pick, policy=r['policy'], policy_md5=r['policy_md5'],
                                                  split=r['split'], seed=r['seed'], held=held_table(runs),
                                                  first_held=held_table(runs, 'first')), indent=1)+'\n')
    print(text)


# ---------------------------------------------------------------- checks
def cmd_check(a):
    import pickle
    from risk_mvp.frontend import api, harness as H
    policy = H.load_policy(a.policy)
    if not callable(getattr(policy, 'candidates', None)):
        sys.exit('the program has no candidates(obs)')
    with open(a.obs, 'rb') as f:
        obs_by = pickle.load(f)['obs']
    bad, seconds = 0, []
    print(f'{"object":28s} candidates  distinct  can hold  need of the pick (x weight)  spread max/min')
    for o, all_obs in obs_by.items():
        if a.objects and o not in a.objects:
            continue
        n, d, ok, pick, spread = [], [], [], [], []
        for obs in all_obs[:a.layouts]:
            t = time.time()
            c = read_candidates(policy, obs)
            seconds.append(time.time()-t)
            plans = [api.validate(p) for p, _ in c]
            errors = [e for p, e in plans if p is None]
            chosen, err = api.validate(policy.plan(obs))
            needs = np.array([x for _, x in c])
            if errors or err or not MIN_CANDIDATES <= len(c) <= MAX_CANDIDATES:
                bad += 1
                print(f'  {o}: {len(c)} candidates, invalid: {errors} {err or ""}')
                continue
            if not same_plan(chosen, plans[int(np.argmin(needs))][0]):
                bad += 1
                print(f'  {o}: plan() is not the candidate with the smallest need')
            fin = needs[np.isfinite(needs)]
            n.append(len(c))
            d.append(n_distinct([p for p, _ in plans]))
            ok.append(len(fin))
            if len(fin):
                pick.append(fin.min())
                spread.append(fin.max()/max(fin.min(), 1e-9))
        if n:
            print(f'{o:28s} {np.mean(n):10.1f}  {np.mean(d):8.1f}  {np.mean(ok):8.1f}  '
                  f'{np.median(pick) if pick else float("nan"):27.2f}  {np.median(spread) if spread else float("nan"):14.2f}')
    print(f'candidates(): median {np.median(seconds):.2f} s, longest {np.max(seconds):.2f} s; {bad} problems')
    if bad:
        sys.exit(1)


def rank_rows(sweeps) -> list:
    """Per layout grasped with every candidate: predicted needs and measured scores (share of KS held at the first
    attempt). sweeps: one {k: (records, picks)} per candidate index. Layouts whose runs disagree on the predicted
    needs, or where a program error left no pick, are dropped."""
    rows, n = [], len(sweeps[0][KS[0]][0])
    for j in range(n):
        needs, score, ident, good = None, {}, None, True
        for i, sw in enumerate(sweeps):
            for k in KS:
                rec, pick = sw[k][0][j], sw[k][1][j]
                key = (rec['object'], rec['layout'])
                if ident not in (None, key):
                    raise ValueError(f'the sweeps cover different layouts: {ident} and {key}')
                ident = key
                if pick['needs'] is None or (needs is not None and pick['needs'] != needs):
                    good = False
                    break
                needs = pick['needs']
                if pick['index'] is not None:
                    score[i] = score.get(i, 0.)+(rec['first'] == 'held')/len(KS)
            if not good:
                break
        if good and len(score) >= 2:
            idx = sorted(score)
            rows.append(dict(object=ident[0], layout=ident[1], score=[score[i] for i in idx],
                             needs=[float('inf') if needs[i] is None else needs[i] for i in idx]))
    return rows


def rank_stats(rows) -> dict:
    def block(rs):
        good = total = 0.
        for r in rs:
            for i in range(len(r['needs'])):
                for j in range(i):
                    dn, ds = r['needs'][i]-r['needs'][j] if r['needs'][i] != r['needs'][j] else 0., \
                             r['score'][i]-r['score'][j]
                    if abs(ds) < 1e-9:
                        continue
                    total += 1
                    good += .5 if dn == 0. else float((dn < 0) == (ds > 0))
        return dict(layouts=len(rs), pairs=int(total), agree=good/total if total else None,
                    best=float(np.mean([r['score'][int(np.argmin(r['needs']))] for r in rs])),
                    random=float(np.mean([np.mean(r['score']) for r in rs])),
                    possible=float(np.mean([np.max(r['score']) for r in rs])))
    return dict(all=block(rows), per_object={o: block([r for r in rows if r['object'] == o])
                                             for o in sorted({r['object'] for r in rows})})


def cmd_rank(a):
    sweeps = [{k: (json.loads((d/f'k{k}'/'results.json').read_text())['records'],
                   json.loads((d/f'k{k}'/'picks.json').read_text())) for k in KS} for d in a.runs]
    if len({len(x) for sw in sweeps for v in sw.values() for x in v}) != 1:
        sys.exit('the sweeps have different numbers of layouts')
    rows = rank_rows(sweeps)
    if not rows:
        sys.exit('no layout has two comparable candidates')
    s = rank_stats(rows)
    lines = ['held = mean over k of the first attempt; agree: of the candidate pairs that differ in simulation, how '
             'often the lower predicted need is the better one (50% = chance)',
             f'{"object":28s} layouts  agree  picked  random  best possible']
    for name, b in [('ALL', s['all']), *s['per_object'].items()]:
        agree = f'{b["agree"]:5.0%}' if b['agree'] is not None else '    -'
        lines.append(f'{name:28s} {b["layouts"]:7d}  {agree}  {b["best"]:6.0%}  {b["random"]:6.0%}  {b["possible"]:13.0%}')
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'rank.json').write_text(json.dumps(dict(stats=s, rows=rows), indent=1)+'\n')
    (a.out/'rank.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


def diff_ci(a: dict, b: dict, n: int = 10000) -> tuple:
    """Mean over objects of b - a (percentage points) and its 95 % interval, resampling objects."""
    if set(a) != set(b):
        raise ValueError('the runs cover different objects')
    d = np.array([100*(np.mean([b[o][k] for k in KS])-np.mean([a[o][k] for k in KS])) for o in sorted(a)])
    boot = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(boot, .025)), float(np.quantile(boot, .975)), d


def cmd_compare(a):
    runs = [(s.partition('=')[0], load_sweep(s.partition('=')[2])) for s in a.runs]
    seeds = {(r['split'], r['seed'], r['layouts_per_object']) for _, sw in runs for r in sw.values()}
    if len(seeds) != 1:
        sys.exit(f'the runs do not share their layouts: {seeds}')
    first = {l: held_table(sw, 'first') for l, sw in runs}
    final = {l: held_table(sw) for l, sw in runs}
    base, lines, res = runs[0][0], [f'{seeds.pop()}, first attempt unless said otherwise'], {}
    for l, _ in runs:
        t, u = first[l], final[l]
        ks = {k: float(np.mean([v[k] for v in t.values()])) for k in KS}
        d, lo, hi, per = diff_ci(first[base], t)
        res[l] = dict(held=ks, mean=float(np.mean(list(ks.values()))),
                      mean_with_retries=float(np.mean([v[k] for v in u.values() for k in KS])),
                      minus_first=dict(points=d, ci95=[lo, hi], worst_object=float(per.min())))
        lines.append(f'{l:16s} '+'  '.join(f'k={k}: {v:.1%}' for k, v in ks.items())+f'  mean {res[l]["mean"]:.1%}  '
                     f'(with retries {res[l]["mean_with_retries"]:.1%})'
                     + ('' if l == base else f'  minus {base}: {d:+.1f} points [{lo:+.1f}, {hi:+.1f}]'))
    lines += ['', f'{"object":28s}'+''.join(f'{l:>14s}' for l, _ in runs)]
    for o in sorted(first[base]):
        lines.append(f'{o:28s}'+''.join(f'{np.mean([first[l][o][k] for k in KS]):14.0%}' for l, _ in runs))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'compare.json').write_text(json.dumps(dict(runs=res, per_object=first), indent=1)+'\n')
    (a.out/'compare.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('dev', 'eval', 'diag', 'sweep'):
        s = sub.add_parser(name)
        if name != 'diag':
            s.add_argument('--pick', default=None, help="'random', 'best' or a candidate's index")
        if name == 'sweep':
            s.add_argument('--mode', choices=('dev', 'eval'), default='dev')
            s.add_argument('--jobs', type=int, default=2)
        s.add_argument('rest', nargs=argparse.REMAINDER)
    c = sub.add_parser('check')
    c.add_argument('--policy', type=Path, required=True)
    c.add_argument('--obs', type=Path, required=True)
    c.add_argument('--objects', nargs='*')
    c.add_argument('--layouts', type=int, default=6)
    r = sub.add_parser('rank')
    r.add_argument('--runs', type=Path, nargs='+', required=True)
    r.add_argument('--out', type=Path, required=True)
    m = sub.add_parser('compare')
    m.add_argument('--runs', nargs='+', required=True, help='label=sweep directory; the first one is the reference')
    m.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    dict(dev=cmd_pass, eval=cmd_pass, diag=cmd_pass, sweep=cmd_sweep, check=cmd_check, rank=cmd_rank,
         compare=cmd_compare)[a.cmd](a)


if __name__ == '__main__':
    main()
