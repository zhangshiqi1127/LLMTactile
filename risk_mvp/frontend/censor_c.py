"""Task 2026-12-20-censor-C: the translator (CensorBayes) from Astra's object-level fragility grade to a damage
threshold, on the 15 phone objects (user's decisions, 2026-12-20):

  grade      Astra looks at each object once (the four-view photo of task grasp-AI, its measured size) and answers
             name, material, a fragility grade (fragile / normal / strong) and its confidence; no newtons. The prompt
             anchors the scale with three training objects (crisp fragile, apple normal, metal pencil case strong).
  data       the grasp program (policies/agent_AO.py) on the 12 training objects, seed 0, 24 layouts; every layout has
             its hidden threshold (harness, log-uniform in the object's damage range) and is grasped once at each of
             LEVELS (thumb force, N, the other pressing fingers in the finger set's ratio): the same hidden threshold
             is grasped len(LEVELS) times. Censored rows per touched finger: survived above its largest sustained
             force, or broke in (lower, sustained] (damage.DamageJudge; the harness's max_finger_N is made the
             sustained force in this process, so the rows are exact).
  translator CensorBayes (risk_mvp/censor_bayes.py, unchanged) with ONE region: the object. Card = grade one-hot,
             confidence, log mass (measured on the robot: the catalogue mass), log of the three sizes. Group prior =
             fitted to the training grasps' outcomes only (--prior outcomes; tasks up to censor-H read the hidden
             thresholds: --prior thresholds). 5 networks, bootstrap of the training objects, familiarity fallback.
             Trained on (current grasp | 0-10 other grasps of the same threshold), so it also serves the update.
  compared   in the grasp episode, all with the same grasp program and damage judged, one grasp per layout:
               grade_table   the grasp program, thumb force by Astra's grade from GRADE_TABLE_N (fixed, not learned)
               translator    ForceBelief (slip_reflex moduleB_fb: risk allocator, damage <= 5 %) on the translator's
                             log-normal belief (median, sigma) of the object
               astra_x4      the same ForceBelief on Astra's own newtons (task grasp-AI) x ASTRA_SCALE, sigma 0.5
             mass for the allocator: the catalogue mass in both (the robot weighs the object).

  python risk_mvp/frontend/censor_c.py ask --photos <dir of ph_*.png> --out $C/astra
  python risk_mvp/frontend/censor_c.py run --level 2 -- run --policy ... --split phone_train --seed 0 --damage --out ..
  python risk_mvp/frontend/censor_c.py run --grades $C/astra/grades.json -- run ... (method grade_table)
  python risk_mvp/frontend/censor_c.py train --data $C/data --grades $C/astra/grades.json --out $C/translator
  python risk_mvp/frontend/censor_c.py props --grades .. --astra-numbers <astra_props.json of grasp-AI> --out $C/props

Task censor-F (2026-12-21, run): --belief / --slip-mm, no allocator, no force-ratio slip reflex. Task censor-G keeps
the allocator with the same belief quantiles: slip_reflex moduleB_fb_q / moduleB_fb_q_slip.
  belief     --belief <props.json> --belief-q Q: the thumb force fixed for the whole grasp at the belief's
             Q-quantile of the object's damage threshold, median x exp(sigma_log x z_Q) (the log-normal of props:
             translator median and sigma; P(break) = Q if the thumb, the largest finger force, judges it), <= FMAX_N;
             the other pressing fingers at the finger set's ratio (as --level / --grades).
  slip       --slip-mm X (with --belief): during the lift and the hold, the slip of the object in the hand = the
             largest displacement, in the wrist frame, of the points of the object where the fingers touched at
             the start of the lift (object frame, so it includes rotation). Above X mm: every pressing finger x
             SLIP_STEP, at most to the belief's SLIP_CAP_Q quantile (thumb), then the reference is taken again (the
             next tighten needs another X mm) after SLIP_COOLDOWN ticks.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

GRADES = ('fragile', 'normal', 'strong')
ANCHORS = dict(ph_crisps='fragile', ph_apple='normal', ph_pencil_case='strong')     # user's examples, training objects
LEVELS = (.25, .5, 1., 2., 4., 8., 16., 32.)        # thumb force (N) of the data grasps
GRADE_TABLE_N = dict(fragile=.5, normal=2., strong=8.)   # thumb force (N) of the grade_table method
ASTRA_SCALE = 4.     # one fixed factor for all objects: about the geometric mean, over the 12 training objects, of the
                     # dataset range's geometric mean over Astra's (3.9; grasp-AI answers); not fitted per object
SIGMA_REGION = .05   # one region: the region offset is ~0
TOUCH_MIN_N = .05
BELIEF_Q, SLIP_STEP, SLIP_CAP_Q, SLIP_COOLDOWN, FMAX_N = .1, 1.1, .2, 5, 25.

PROMPT = """You are helping a robot hand pick up an object without crushing, denting, bruising or cracking it.

The image shows ONE object from four directions (2x2 grid, the camera circles the object, 35 degrees above the
table). Its measured bounding box as it stands on the table is {dims} mm (length x width x height).

Judge how easily ONE robot fingertip pressing on it damages it, as one of three grades:
  fragile  damaged by a light touch (for example a single potato crisp),
  normal   takes a firm grip but can be bruised or dented (for example an apple),
  strong   no ordinary fingertip force damages it (for example a metal pencil case).
Judge from what you see (shape, material, wall thickness, texture) and the size. Do not give forces in newtons.

Answer with JSON only, no other text, exactly this shape:
{{"name": "<what the object is>", "material": "<material>", "grade": "fragile" | "normal" | "strong",
  "confidence": <0-1>}}"""

SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['name', 'material', 'grade', 'confidence'],
          'properties': {'name': {'type': 'string'}, 'material': {'type': 'string'},
                         'grade': {'type': 'string', 'enum': list(GRADES)}, 'confidence': {'type': 'number'}}}


# ---------------------------------------------------------------- Astra's grade
def parse(raw: str) -> dict:
    t = raw.strip()
    d = json.loads(t[t.find('{'):t.rfind('}')+1])
    if d['grade'] not in GRADES:
        raise ValueError(f"grade {d['grade']!r}")
    c = float(d['confidence'])
    if not 0 <= c <= 1:
        raise ValueError(f'confidence {c}')
    return dict(name=str(d['name']), material=str(d['material']), grade=d['grade'], confidence=c)


def cmd_ask(a):
    from risk_mvp.frontend import astra_props as AP, phone15
    from risk_mvp.grasp.vlm_select import ask_json
    from risk_mvp.vlm_query import codex_flags, preflight
    from risk_mvp.astra_model import EFFORT, MODEL
    objs = phone15.install()
    ids = a.objects or sorted(objs)
    (a.out/'logs').mkdir(parents=True, exist_ok=True)
    codex = shutil.which(a.codex) or a.codex
    flags = codex_flags(codex)
    preflight(codex, flags, MODEL, EFFORT, log=a.out/'logs'/'preflight.log')
    grades, raw_all = {}, {}
    for oid in ids:
        photo = a.photos/f'{oid}.png'
        if not photo.exists():
            sys.exit(f'no photo {photo}')
        text = PROMPT.format(dims=AP.dims_mm(oid))
        raw = ask_json(codex, flags, photo, text, SCHEMA, MODEL, EFFORT, a.timeout, log=a.out/'logs'/f'{oid}.log')
        raw_all[oid] = dict(raw=raw, prompt=text)
        grades[oid] = parse(raw)
        print(f"{oid:18s} {grades[oid]['grade']:8s} conf {grades[oid]['confidence']:.2f}  {grades[oid]['name']}"
              f"  ({grades[oid]['material']})", flush=True)
    (a.out/'raw.json').write_text(json.dumps(raw_all, indent=1, ensure_ascii=False)+'\n')
    (a.out/'grades.json').write_text(json.dumps(grades, indent=1, ensure_ascii=False)+'\n')
    off = {o: (grades[o]['grade'], g) for o, g in ANCHORS.items() if o in grades and grades[o]['grade'] != g}
    print('anchors answered as given' if not off else f'ANCHORS ANSWERED DIFFERENTLY (answer, given): {off}')
    print('WROTE', a.out/'grades.json')


# ---------------------------------------------------------------- the episode patches
def install_sustained():
    """damage.DamageJudge with max_raw kept equal to the largest sustained force (the harness copies max_raw into
    max_finger_N): a survived finger's row is then exact (threshold >= it)."""
    from risk_mvp import damage as D
    if getattr(D, '_censor_c', False):
        return
    Base = D.DamageJudge

    class Sustained(Base):
        def update(self, F, step):
            newly = super().update(F, step)
            self.max_raw = self.max_sustained.copy()
            return newly
    D.DamageJudge = Sustained
    D._censor_c = True


def fixed_hold(thumb_N):
    """harness.hold_forces replaced: the thumb gets thumb_N (a number, or {object: N} by the runner's object), the
    other pressing fingers the finger set's ratio of it; nothing depends on the true mass or friction."""
    from risk_mvp.frontend import harness as H
    from risk_mvp.grasp import library as L

    def hold(forces, finger_set, mass_kg, mu, k=H.HOLD_K):
        t = thumb_N[CURRENT['oid']] if isinstance(thumb_N, dict) else thumb_N
        default = L.press_targets(finger_set, ('thumb', 'index', 'middle'))
        return {f: round(float(t)*default[f]/default['thumb'], 3) for f in forces}
    return hold


CURRENT = dict(oid=None)


def install_fixed(thumb_N):
    from risk_mvp.frontend import harness as H
    H.hold_forces = fixed_hold(thumb_N)
    Base = H.SimRunner
    if getattr(Base, '_censor_c', False):
        return

    class Runner(Base):
        _censor_c = True

        def __init__(self, oid, *args, **kw):
            self._censor_oid = oid
            super().__init__(oid, *args, **kw)

        def run(self, plans, *args, **kw):
            CURRENT['oid'] = self._censor_oid
            return super().run(plans, *args, **kw)
    H.SimRunner = Runner


def belief_force(props: dict, q: float) -> dict:
    """{object: the q-quantile (N) of its log-normal damage threshold}, <= FMAX_N."""
    from scipy.stats import norm
    z = float(norm.ppf(q))
    return {o: round(min(FMAX_N, float(np.sqrt(v['safe_force_N'][0]*v['safe_force_N'][1]))
                         * float(np.exp(float(v.get('sigma_log', .5))*z))), 4) for o, v in props.items()}


class SlipTighten:
    """on_tick part: tighten every pressing finger when the object has slipped more than mm in the hand."""

    def __init__(self, sc, fingers, targets: dict, cap_thumb: float, mm: float, step: float = SLIP_STEP,
                 cooldown: int = SLIP_COOLDOWN):
        self.sc, self.fingers, self.targets = sc, tuple(fingers), targets
        E = self.E = sc.E
        self.base = {f: np.asarray(targets[f], float).copy() for f in self.fingers}
        thumb = self.base.get('thumb', next(iter(self.base.values())))
        self.max_scale = np.maximum(1., cap_thumb/np.maximum(thumb, 1e-6))
        self.mm, self.step, self.cooldown = float(mm), float(step), int(cooldown)
        self.scale = np.ones(E)
        self.anchor = [None]*E            # (n, 3) object-frame points
        self.ref = [None]*E               # (n, 3) their wrist-frame positions at the reference
        self.first_ref = [None]*E
        self.last = np.full(E, -10**6)
        self.tick = 0
        self.slip_max_mm = np.zeros(E)
        self.events = [[] for _ in range(E)]

    def _hand(self, pts_obj, center, R, wp, Rw):
        world = pts_obj@R.T+center
        return (world-wp)@Rw

    def update(self, c, phase):
        from risk_mvp.scene import quat_to_mat
        self.tick += 1
        if phase not in ('lift', 'hold'):
            return
        center, R = self.sc.object_pose()
        wp, wq = self.sc.wrist_pose()
        Rw = quat_to_mat(wq)
        for e in range(self.E):
            if self.anchor[e] is None:
                pts = [np.asarray(c[f]['point'][e], float) for f in self.fingers if bool(np.asarray(c[f]['has'])[e])]
                pts = np.array(pts) if pts else center[e][None]
                self.anchor[e] = (pts-center[e])@R[e]
                self.ref[e] = self._hand(self.anchor[e], center[e], R[e], wp[e], Rw[e])
                self.first_ref[e] = self.ref[e].copy()
                continue
            now = self._hand(self.anchor[e], center[e], R[e], wp[e], Rw[e])
            total = 1000*float(np.linalg.norm(now-self.first_ref[e], axis=1).max())
            self.slip_max_mm[e] = max(self.slip_max_mm[e], total)
            d = 1000*float(np.linalg.norm(now-self.ref[e], axis=1).max())
            if d > self.mm and self.tick-self.last[e] >= self.cooldown and self.scale[e] < self.max_scale[e]-1e-9:
                self.scale[e] = min(self.scale[e]*self.step, self.max_scale[e])
                for f in self.fingers:
                    self.targets[f][e] = self.base[f][e]*self.scale[e]
                self.last[e] = self.tick
                self.ref[e] = now
                self.events[e].append((self.tick, round(d, 2), round(float(self.scale[e]), 3)))

    def summary(self, e) -> dict:
        return dict(mode='belief_slip', slip_mm=self.mm, slip_max_mm=round(float(self.slip_max_mm[e]), 2),
                    tightens=len(self.events[e]), scale=round(float(self.scale[e]), 3),
                    max_scale=round(float(self.max_scale[e]), 3),
                    final_forces={f: round(float(self.targets[f][e]), 3) for f in self.fingers},
                    events=self.events[e][:20])


def install_slip(caps: dict, mm: float):
    """Wrap grasp/episode.run_grasp_episode (this process): SlipTighten in the on_tick, its summary in each row's
    force_module."""
    from risk_mvp.grasp import episode as GE
    if getattr(GE, '_censor_slip', False):
        return
    orig = GE.run_grasp_episode

    def wrapped(sc, spec, rel, quats, fingers=None, targets=None, on_tick=None, **kw):
        targets = {f: np.array(np.broadcast_to(np.asarray(v, float), (sc.E,))) for f, v in (targets or {}).items()}
        st = SlipTighten(sc, fingers or tuple(targets), targets, caps[CURRENT['oid']], mm)

        def tick(c, phase, att):
            st.update(c, phase)
            if on_tick is not None:
                on_tick(c, phase, att)
        rows, extra = orig(sc, spec, rel, quats, fingers=fingers, targets=targets, on_tick=tick, **kw)
        for e, row in enumerate(rows):
            row['force_module'] = st.summary(e)
        return rows, extra
    GE.run_grasp_episode = wrapped
    GE._censor_slip = True


def cmd_run(a):
    from risk_mvp.frontend import phone15, eval_stages
    phone15.install(asset_damage=a.asset_damage)
    install_sustained()
    if sum(x is not None for x in (a.level, a.grades, a.belief)) > 1:
        sys.exit('one of --level, --grades, --belief')
    if a.slip_mm is not None and a.belief is None:
        sys.exit('--slip-mm needs --belief')
    forces = None
    if a.belief is not None:
        props = json.loads(a.belief.read_text())
        forces = belief_force(props, a.belief_q)
        install_fixed(forces)
        if a.slip_mm is not None:
            install_slip(belief_force(props, SLIP_CAP_Q), a.slip_mm)
    elif a.level is not None:
        install_fixed(float(a.level))
    elif a.grades is not None:
        g = json.loads(a.grades.read_text())
        install_fixed({o: GRADE_TABLE_N[v['grade']] for o, v in g.items()})
    if a.q_cap is not None:
        from risk_mvp.frontend import slip_reflex
        if not slip_reflex.Q_FLOOR <= a.q_cap < 1:
            sys.exit(f'--q-cap must be in [{slip_reflex.Q_FLOOR}, 1)')
        slip_reflex.Q_CAP = float(a.q_cap)
    rest = a.rest[1:] if a.rest[:1] == ['--'] else a.rest
    sys.argv = ['eval_stages.py']+rest
    eval_stages.main()
    if '--out' in rest:
        out = Path(rest[rest.index('--out')+1])
        (out/'level.json').write_text(json.dumps(dict(level=a.level, grades=str(a.grades) if a.grades else None,
                                                      belief=str(a.belief) if a.belief else None, belief_q=a.belief_q,
                                                      slip_mm=a.slip_mm, q_cap=a.q_cap, thumb_N=forces))+'\n')


# ---------------------------------------------------------------- data -> CensorBayes samples
def grasp_rows(att: dict) -> list:
    """Censored rows (region 0: the object) of one grasp attempt."""
    mx = att.get('max_finger_N') or {}
    fingers = list(mx)
    ev = att.get('damage_event') if att.get('broke') else None
    rows = []
    for i, f in enumerate(fingers):
        if ev is not None and ev['region'] == i:
            rows.append(dict(region=0, broke=True, lower=float(ev['lower_N']), upper=float(ev['sustained_N']),
                             finger=f))
        elif float(mx[f]) > TOUCH_MIN_N:
            rows.append(dict(region=0, broke=False, lower=float(mx[f]), upper=None, finger=f))
    return rows


def load_data(dirs) -> dict:
    """{(object, layout): {'threshold_N', 'grasps': [{'level', 'rows', 'outcome'}]}} from the runs' results.json."""
    inst = {}
    for d in dirs:
        d = Path(d)
        res = json.loads((d/'results.json').read_text())
        level = json.loads((d/'level.json').read_text())['level'] if (d/'level.json').exists() else None
        for rec in res['records']:
            if not rec['attempts']:
                continue
            att = rec['attempts'][0]
            if 'threshold_N' not in att:
                continue
            key = (rec['object'], int(rec['layout']))
            e = inst.setdefault(key, dict(threshold_N=float(att['threshold_N']), grasps=[]))
            if abs(e['threshold_N']-float(att['threshold_N'])) > 1e-6:
                raise ValueError(f'{key}: threshold differs between runs ({d})')
            e['grasps'].append(dict(level=level, rows=grasp_rows(att), outcome=att['outcome']))
    return inst


def card(oid: str, grade: dict, mass_kg: float, extent_m) -> np.ndarray:
    from risk_mvp.censor_bayes import SUMMARY_DIM
    g = np.zeros(len(GRADES))
    g[GRADES.index(grade['grade'])] = 1.
    ext = np.log(np.sort(np.maximum(np.asarray(extent_m, float), 1e-3))[::-1])
    f = np.concatenate([g, [float(grade['confidence']), np.log(float(mass_kg))], ext, np.zeros(SUMMARY_DIM)])
    return f[None].astype(np.float32)                                  # (1 region, D)


def object_info(oids):
    from risk_mvp import objects as O
    return {o: dict(mass_kg=float(O.CATALOG[o]['mass_kg']), extent_m=[float(x) for x in O.load(o)['extent_m']])
            for o in oids}


def samples_from(inst: dict, grades: dict, info: dict) -> list:
    out = []
    for (oid, lay), e in inst.items():
        c = card(oid, grades[oid], info[oid]['mass_kg'], info[oid]['extent_m'])
        for j, g in enumerate(e['grasps']):
            if not g['rows']:
                continue
            pool = [r for i, h in enumerate(e['grasps']) if i != j for r in h['rows']]
            out.append(dict(obj=dict(oid=oid, group='all', variant=None, layout=lay), cards=c, rows=g['rows'],
                            pool_rows=pool, arc_rows=[]))
    return out


def group_prior(inst: dict, source: str = 'outcomes') -> dict:
    """The prior before any grasp: log threshold ~ N(log median_N, sigma_obj) over the training instances.
    'outcomes'    maximum likelihood from the censored grasp rows only (survived / broke), as the translator itself;
                  the hidden thresholds are never read.
    'thresholds'  median and spread of the hidden thresholds: a privileged reference, not the method."""
    if source == 'thresholds':
        t = np.log([e['threshold_N'] for e in inst.values()])
        m, sd = float(np.median(t)), float(t.std())
    elif source == 'outcomes':
        m, sd = fit_outcomes([[r for g in e['grasps'] for r in g['rows']] for e in inst.values()])
    else:
        raise ValueError(f'prior source {source!r}')
    return {'all': dict(median_N=float(np.exp(m)), sigma_obj=max(sd, .1), sigma_region=SIGMA_REGION, source=source)}


def fit_outcomes(rows_list, steps=500, tol=1e-6) -> tuple:
    """(mean, sd) of the log thresholds by EM, from each instance's censored rows (all its grasps share one hidden
    threshold); the same row likelihood and grid as CensorBayes."""
    from risk_mvp import censor_bayes as CB
    rows_list = [r for r in rows_list if r]
    if not rows_list:
        raise ValueError('no censored rows to fit the prior')
    logL = CB.rows_loglik(rows_list, 1)[:, 0].numpy().astype(float)                    # (instances, grid)
    x = CB.X.numpy().astype(float)
    m, sd = float(np.log(3.)), 1.
    for _ in range(steps):
        lw = logL-.5*((x-m)/sd)**2
        w = np.exp(lw-lw.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        m_new = float((w@x).mean())
        sd_new = max(float((w@(x-m_new)**2).mean())**.5, .1)
        done = abs(m_new-m)+abs(sd_new-sd) < tol
        m, sd = m_new, sd_new
        if done:
            break
    return m, sd


def belief(ens, grades: dict, info: dict) -> dict:
    """{object: median_N, sigma_log, trust} of the translator before any grasp."""
    out = {}
    for oid in grades:
        s = dict(obj=dict(oid=oid, group='all', variant=None),
                 cards=card(oid, grades[oid], info[oid]['mass_kg'], info[oid]['extent_m']), rows=[], arc_rows=[])
        mu_s, sd_s, mu_d, sd_d, _, w = ens.params([s], 1)
        m = float((mu_s[0]+mu_d[0, 0]).item())
        sd = float(((sd_s[0]**2+sd_d[0, 0]**2)**.5).item())
        out[oid] = dict(median_N=round(float(np.exp(m)), 4), sigma_log=round(sd, 4), trust=round(float(w[0].item()), 3))
    return out


def cmd_train(a):
    import torch
    from risk_mvp import censor_bayes as CB
    from risk_mvp.frontend import phone15
    phone15.install(asset_damage=a.asset_damage)
    dirs = sorted(p for p in a.data.iterdir() if (p/'results.json').exists())
    inst = load_data(dirs)
    grades = json.loads(a.grades.read_text())
    info = object_info(sorted(grades))
    train = samples_from(inst, grades, info)
    gp = group_prior(inst, a.prior)
    objs = sorted({k[0] for k in inst})
    print(f'{len(inst)} thresholds of {len(objs)} objects, {len(train)} grasp samples; group prior {gp["all"]}')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ens = CB.train(train, gp, members=a.members, steps=a.steps, seed=a.seed, device=dev, log=print)
    ens.device = 'cpu'
    ens.nets = [n.cpu() for n in ens.nets]
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(ensemble=ens, group_prior=gp, grades=grades, objects=objs), a.out/'translator.pt')
    b = belief(ens, grades, info)
    rng = phone15_ranges()
    rep = {}
    for oid, v in b.items():
        lo, hi = rng[oid]
        rep[oid] = dict(v, grade=grades[oid]['grade'], train=oid in objs, dataset_range_N=[lo, hi],
                        dataset_median_N=round(float(np.sqrt(lo*hi)), 3))
        print(f"{oid:18s} {'train' if oid in objs else 'TEST ':5s} {grades[oid]['grade']:8s} median {v['median_N']:7.2f} N"
              f"  sigma {v['sigma_log']:.2f}  trust {v['trust']:.2f}   dataset {lo:g}-{hi:g} N", flush=True)
    (a.out/'belief.json').write_text(json.dumps(rep, indent=1)+'\n')
    print('WROTE', a.out/'translator.pt', a.out/'belief.json')


def phone15_ranges() -> dict:
    from risk_mvp import objects as O
    return {o: tuple(float(x) for x in O.CATEGORIES[O.CATALOG[o]['category']]) for o in O.CATALOG
            if str(O.CATALOG[o].get('category', '')).startswith('phone:')}


# ---------------------------------------------------------------- ForceBelief inputs of the compared methods
def cmd_props(a):
    from risk_mvp.frontend import phone15
    phone15.install()
    grades = json.loads(a.grades.read_text())
    info = object_info(sorted(grades))
    a.out.mkdir(parents=True, exist_ok=True)
    b = json.loads(a.belief.read_text())
    tr = {o: dict(mass_kg=info[o]['mass_kg'], safe_force_N=[b[o]['median_N']]*2, sigma_log=b[o]['sigma_log'],
                  source='translator', trust=b[o]['trust']) for o in grades}
    out = dict(translator=tr)
    if a.astra_numbers is not None:
        nums = json.loads(a.astra_numbers.read_text())
        out['astra_x4'] = {o: dict(mass_kg=info[o]['mass_kg'], safe_force_N=[ASTRA_SCALE*float(x) for x in nums[o]['safe_force_N']],
                  source=f'astra_numbers x{ASTRA_SCALE:g}') for o in grades}
    for name, d in out.items():
        (a.out/f'{name}.json').write_text(json.dumps(d, indent=1)+'\n')
        print('WROTE', a.out/f'{name}.json')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    k = sub.add_parser('ask')
    k.add_argument('--photos', type=Path, required=True)
    k.add_argument('--out', type=Path, required=True)
    k.add_argument('--objects', nargs='*')
    k.add_argument('--codex', default='codex')
    k.add_argument('--timeout', type=int, default=600)
    r = sub.add_parser('run', help='eval_stages.py with fixed thumb force (--level / --grades); rest after --')
    r.add_argument('--level', type=float, default=None)
    r.add_argument('--grades', type=Path, default=None)
    r.add_argument('--belief', type=Path, default=None, help='props.json: thumb fixed at the belief quantile')
    r.add_argument('--belief-q', type=float, default=BELIEF_Q)
    r.add_argument('--slip-mm', type=float, default=None, help='with --belief: tighten after this slip (mm)')
    r.add_argument('--q-cap', type=float, default=None,
                   help='--hold moduleB_fb_q: the cap quantile (slip_reflex.Q_CAP, default 0.2; task censor-H)')
    r.add_argument('rest', nargs=argparse.REMAINDER)
    t = sub.add_parser('train')
    t.add_argument('--data', type=Path, required=True)
    t.add_argument('--grades', type=Path, required=True)
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--members', type=int, default=5)
    t.add_argument('--steps', type=int, default=3000)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--prior', choices=('outcomes', 'thresholds'), default='outcomes',
                   help='thresholds: a reference that reads the hidden thresholds')
    for q in (r, t):
        q.add_argument('--asset-damage', action='store_true',
                       help='the current damage ranges of the dataset (default: the frozen phone15 benchmark ranges)')
    p = sub.add_parser('props')
    p.add_argument('--grades', type=Path, required=True)
    p.add_argument('--belief', type=Path, required=True)
    p.add_argument('--astra-numbers', type=Path, default=None, help='also write astra_x4.json')
    p.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    dict(ask=cmd_ask, run=cmd_run, train=cmd_train, props=cmd_props)[a.cmd](a)


if __name__ == '__main__':
    main()
