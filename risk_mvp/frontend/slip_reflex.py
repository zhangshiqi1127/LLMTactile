"""Task grasp-AI: ForceBelief inside the grasp episode of the 48 / 51-object evaluation, with and without a slip reflex.

The evaluation (eval_stages -> harness.SimRunner -> grasp/episode.run_grasp_episode) gives every finger a fixed force
for the whole grasp. Here ForceBelief sets the forces instead, tick by tick, and in 'moduleB_fb_slip' it also reacts to
slip. Nothing locked is edited: harness.SimRunner is replaced by a subclass and run_grasp_episode is wrapped for the
duration of one episode (its on_tick hook may edit the force targets in place, as the earlier force modules did).

  belief     Astra's object-level estimate (astra_props.json: safe_force_N, mass_kg), one region: log-normal damage
             threshold, median = geometric mean of the range, log-sd SIGMA (moduleb.py's belief) -> cumulative hazard
             (prior.lognormal_hazard). The objects have no Astra region labels yet.
  regions    one per pressing finger, each with the object's hazard (task grasp-AK: the one shared region of tasks AI / AJ
             summed the three fingers' forces against a single fingertip's threshold, 2-3x too cautious; the
             simulator judges damage per finger).
  allocator  risk_mvp/allocator.Allocator, mode 'risk', as eval_seq runs it: gravity of Astra's mass x (1 + MASS_MARGIN)
             in the current object frame, hard friction cone MU_HAT / MIN_SAFETY, soft cone at MU_HAT / SAFETY,
             damage probability <= EPS, each finger <= FMAX_N. Built per env from the contacts once all pressing fingers
             touch and the close's force ramp is done (points and inward normals in the object frame), re-solved every
             ALLOC_EVERY ticks with the current object orientation. Before that the plan's forces hold. Every finger
             gets at least MIN_N (task AJ: light objects were left at 0-0.06 N).
  preload    the forces ramp from the plan's to the allocation over PRELOAD_TICKS while the object is still on the
             table (the close goes on after all fingers touch), so the lift starts at the allocated grip.
Slip reflex ('moduleB_fb_slip' only), during the lift and the hold:
  observe    friction use r = max over pressing fingers in contact (fn > FN_MIN) of tangential / normal force: task K
             measured ~0.2-0.4 on grasps that held and ~0.5-0.7 on those that came loose.
  correct    r > R_TARGET: the friction estimate is lowered, k <- k x max(1 / STEP_MAX, R_TARGET / r) (k >= K_MIN), and the
             allocator re-solves at once with MU_HAT x k. The allocator decides the new forces, under the damage budget.
  logged     in both modes: the largest friction use before the first loss of contact (r_max) and the first tick it
             exceeds R_TARGET (first_trigger_tick; in 'moduleB_fb' only when the reflex would have fired).
  limit      a corrected solution whose damage probability exceeds max(EPS, that of the uncorrected one) is not taken:
             the grip stays, the env is 'at limit'. Slipping on for ABORT_TICKS ticks at the limit sets 'abort' (safe
             give-up: on the robot the arm would set the object down). An attempt that ends lost after an abort that
             came before the first loss of contact is counted 'abort', apart from dropped and broken.
  lift       two stages: up LIFT_STAGES[0] ticks to LIFT_FRAC1 of the 5 cm, still for LIFT_STAGES[1] ticks, then the rest
             in LIFT_STAGES[2] ticks (instead of one 60-tick lift): task K saw objects come loose 7-29 ticks into the
             lift, too soon to react; the pause lets the reflex correct the grip with the object 5 mm up.
Per-finger reflex ('moduleB_fb_finger', task grasp-AL), during the lift and the hold, same staged lift, no abort:
  observe    each pressing finger's own friction use r_j = tangential / normal (in contact, fn > FN_MIN). Task AK
             offline: the finger that later slid off was above 0.54 five ticks before in 52% of the cases, while
             a finger of a grasp that held reached its 0.54 in 20% (the max over fingers caught 13%).
  correct    r_j > R_FINGER: at once (this tick, not at the next 4-tick re-solve) that finger's force and the
             opposing ones' (the thumb's for index / middle / ...; all the others' for the thumb) go up by BOOST
             (a factor on the allocator's forces, kept for the rest of the grasp; each finger at most FMAX_N; a
             finger boosted again only after BOOST_COOLDOWN ticks, the force controller's time to follow).
  limit      the boosted forces are taken only if the damage probability they carry under the belief
             (1 - exp(-sum_j H(f_j + MARGIN_N)), per finger region) stays <= max(EPS, that of the unboosted
             forces): else the grip stays and the env is 'at limit' (logged; no abort in this mode).
"""
from __future__ import annotations

import contextlib
from typing import Optional

import numpy as np

FB_MODES = ('moduleB_fb', 'moduleB_fb_slip', 'moduleB_fb_finger')
MU_HAT, MIN_SAFETY, SAFETY = .5, 1.3, 2.          # eval_seq's defaults
EPS, MARGIN_N, MASS_MARGIN, FMAX_N, SIGMA = .05, .1, .1, 25., .5
MIN_N = .3                         # every finger at least this (keeps contact; moduleb.MIN_N)
ALLOC_EVERY, PRELOAD_TICKS = 4, 30
R_TARGET, STEP_MAX, K_MIN, FN_MIN, ABORT_TICKS = .45, 1.3, .2, .05, 3
LIFT_STAGES, LIFT_FRAC1 = (30, 30, 60), .1
R_FINGER, BOOST, BOOST_COOLDOWN = .55, 1.3, 3
G = 9.81


def object_hazard(safe_force_N, k: int = 1, sigma: float = SIGMA) -> np.ndarray:
    from risk_mvp.prior import lognormal_hazard
    lo, hi = (float(x) for x in safe_force_N)
    return lognormal_hazard(np.full(k, np.sqrt(max(lo, 1e-3)*max(hi, 1e-3))), np.full(k, float(sigma)))


def damage_prob(forces, hazard, margin: float = MARGIN_N) -> float:
    """1 - exp(-sum_j H_j(f_j + margin)): the belief's damage probability of per-finger normal forces."""
    from risk_mvp.allocator import GRID_N
    h = np.asarray(hazard, float)
    s = sum(float(np.interp(float(f)+margin, GRID_N, h[j])) for j, f in enumerate(forces))
    return float(1-np.exp(-s))


def opposing(fingers, j: int) -> list:
    """Fingers that push against finger j: the thumb for any other finger, all the others for the thumb (and
    for a grasp without the thumb)."""
    names = list(fingers)
    if names[j] != 'thumb' and 'thumb' in names:
        return [names.index('thumb')]
    return [i for i in range(len(names)) if i != j]


def lift_profile(i: int) -> float:
    """Fraction of the lift height at lift tick i (1-based) of the staged lift."""
    a, b, c = LIFT_STAGES

    def sm(x):
        x = min(max(x, 0.), 1.)
        return x*x*(3-2*x)
    if i <= a:
        return LIFT_FRAC1*sm(i/a)
    if i <= a+b:
        return LIFT_FRAC1
    return LIFT_FRAC1+(1-LIFT_FRAC1)*sm((i-a-b)/c)


class FBLoop:
    """ForceBelief for the E envs of one episode; update() is the episode's on_tick (edits targets in place)."""

    def __init__(self, sc, fingers, targets: dict, mass_hat: float, hazard: np.ndarray, slip: bool, com_obj=None,
                 finger: bool = False):
        from risk_mvp.grasp.episode import RAMP_TICKS
        self.sc, self.fingers, self.targets = sc, tuple(fingers), targets
        self.mass_hat, self.slip, self.finger = float(mass_hat), bool(slip), bool(finger)
        h = np.asarray(hazard, float).reshape(-1, np.asarray(hazard).shape[-1])
        self.hazard = np.repeat(h[:1], len(self.fingers), 0)          # the object's curve, once per finger
        self.com = com_obj
        self.ramp_ticks = RAMP_TICKS
        E = self.E = sc.E
        n = len(self.fingers)
        self.start = np.stack([np.asarray(targets[f], float).copy() for f in self.fingers], 1)   # plan forces
        self.alloc = [None]*E
        self.t0 = np.full(E, -1)                   # tick the allocator was built (preload start)
        self.fn = np.full((E, n), np.nan)          # latest allocation
        self.k = np.ones(E)
        self.p_ref = np.full(E, EPS)
        self.at_limit = np.zeros(E, bool)
        self.slip_run = np.zeros(E, int)
        self.abort = np.full(E, -1)
        self.loss = np.full(E, -1)
        self.first_trigger = np.full(E, -1)
        self.corrections = np.zeros(E, int)
        self.rejected = np.zeros(E, int)
        self.solves = np.zeros(E, int)
        self.solve_fail = np.zeros(E, int)
        self.infeasible = np.zeros(E, int)
        self.r_max = np.zeros(E)
        self.p_last = np.full(E, np.nan)
        self.max_target = np.zeros((E, n))
        self.boost = np.ones((E, n))               # per-finger factor on the allocation (moduleB_fb_finger)
        self.boost_tick = np.full((E, n), -10**6)
        self.boosts = np.zeros(E, int)
        self.boost_rejected = np.zeros(E, int)
        self.first_boost = np.full(E, -1)
        self.boost_finger = [[] for _ in range(E)]  # (tick, finger, r_j) of each boost
        self.r_max_f = np.zeros((E, n))            # per-finger friction use before the first loss
        self.tick = 0
        self.lift_tick0 = -1
        self.phase = None

    # ------------------------------------------------------------ allocator
    def _build(self, e, c, center, R):
        from risk_mvp.allocator import Allocator, Contacts
        from risk_mvp.episode import safe_normal
        pos, nrm = [], []
        for f in self.fingers:
            p = R[e].T@(np.asarray(c[f]['point'][e], float)-center[e])
            nrm.append(safe_normal(R[e].T@np.asarray(c[f]['normal'][e], float), p))
            pos.append(p)
        n = len(pos)                       # one region per finger: each is judged against a single fingertip's threshold
        self.alloc[e] = Allocator(Contacts(np.array(pos), np.array(nrm), np.arange(n), list(self.fingers)), n,
                                  mode='risk')
        self.t0[e] = self.tick

    def _solve(self, e, R, k: float) -> Optional[dict]:
        from risk_mvp.allocator import gravity_wrench
        w = gravity_wrench(self.mass_hat*(1+MASS_MARGIN), R[e], com=self.com)
        try:
            rep = self.alloc[e].solve(w_ext=w, mu=MU_HAT*k/MIN_SAFETY, fmax=FMAX_N, margin=MARGIN_N,
                                      safety=max(1., SAFETY/MIN_SAFETY), hazard=self.hazard, eps=EPS)
        except Exception:                                  # noqa: BLE001  (solver failure: keep the last forces)
            self.solve_fail[e] += 1
            return None
        self.solves[e] += 1
        if rep.get('f') is None or not np.all(np.isfinite(rep['fn'])):
            self.solve_fail[e] += 1
            return None
        if not rep['feasible']:
            self.infeasible[e] += 1
        return rep

    def _take(self, e, rep):
        self.fn[e] = [max(MIN_N, rep['finger_normal'][f]) for f in self.fingers]
        self.p_last[e] = rep.get('damage_prob_bound', np.nan)

    # ------------------------------------------------------------ on_tick
    def update(self, c, phase, all_touch_tick):
        n_prev = self.tick                       # hand ticks before this one (the episode's tick_no)
        self.tick += 1
        self.phase = phase
        if phase == 'lift' and self.lift_tick0 < 0:
            self.lift_tick0 = self.tick
        center, R = self.sc.object_pose()
        lifting = phase in ('lift', 'hold')
        has = np.stack([np.asarray(c[f]['has'], bool) for f in self.fingers], 1)
        fn = np.stack([np.asarray(c[f]['fn'], float) for f in self.fingers], 1)
        ft = np.stack([np.asarray(c[f]['tangential'], float) for f in self.fingers], 1)
        if lifting:
            lost = ~has.all(1) & (self.loss < 0)
            self.loss[lost] = self.tick
        for e in range(self.E):
            if self.alloc[e] is None:
                ready = all_touch_tick[e] >= 0 and n_prev-all_touch_tick[e] >= self.ramp_ticks and has[e].all()
                if not ready:
                    continue
                self._build(e, c, center, R)
            due = (self.tick-self.t0[e]) % ALLOC_EVERY == 0
            r = 0.
            if lifting:                    # friction use, logged in both modes (the plain one: when it would trigger)
                ok = has[e] & (fn[e] > FN_MIN)
                r = float(np.max(ft[e][ok]/fn[e][ok])) if ok.any() else 0.
                if self.loss[e] < 0:
                    self.r_max[e] = max(self.r_max[e], r)
                if r > R_TARGET and self.first_trigger[e] < 0:
                    self.first_trigger[e] = self.tick
                if self.loss[e] < 0:
                    rj = np.where(ok, ft[e]/np.maximum(fn[e], 1e-9), 0.)
                    self.r_max_f[e] = np.maximum(self.r_max_f[e], rj)
            if self.finger and lifting and np.all(np.isfinite(self.fn[e])):
                self._finger_reflex(e, has[e], fn[e], ft[e])
            if self.slip and lifting and self.abort[e] < 0:
                if r > R_TARGET:
                    if not self.at_limit[e]:
                        k_try = max(K_MIN, self.k[e]*max(1/STEP_MAX, R_TARGET/r))
                        if k_try < self.k[e]-1e-9:
                            rep = self._solve(e, R, k_try)
                            if rep is not None and rep.get('damage_prob_bound', 1.) <= max(EPS, self.p_ref[e])+1e-4:
                                self.k[e] = k_try
                                self.corrections[e] += 1
                                self._take(e, rep)
                                due = False
                            else:
                                self.rejected[e] += 1
                                self.at_limit[e] = True
                                due = True             # re-solve at the kept estimate (restores the warm start)
                        else:
                            self.at_limit[e] = True
                    if self.at_limit[e]:
                        self.slip_run[e] += 1
                        if self.slip_run[e] >= ABORT_TICKS:
                            self.abort[e] = self.tick
                else:
                    self.slip_run[e] = 0
            if due:
                rep = self._solve(e, R, self.k[e])
                if rep is not None:
                    if self.k[e] >= 1.:
                        self.p_ref[e] = rep.get('damage_prob_bound', EPS)
                    self._take(e, rep)
            if np.all(np.isfinite(self.fn[e])):
                a = min(1., (self.tick-self.t0[e]+1)/PRELOAD_TICKS)
                for i, f in enumerate(self.fingers):
                    goal = min(FMAX_N, self.fn[e, i]*self.boost[e, i])
                    self.targets[f][e] = self.start[e, i]+a*(goal-self.start[e, i])
                    self.max_target[e, i] = max(self.max_target[e, i], self.targets[f][e])

    def _finger_reflex(self, e, has, fn, ft):
        ok = has & (fn > FN_MIN)
        r = np.where(ok, ft/np.maximum(fn, 1e-9), 0.)
        for j in np.argsort(-r):
            if r[j] <= R_FINGER:
                break
            if self.tick-self.boost_tick[e, j] < BOOST_COOLDOWN:
                continue
            idx = [j]+opposing(self.fingers, j)
            new = self.boost[e].copy()
            new[idx] *= BOOST
            cur = np.minimum(FMAX_N, self.fn[e]*self.boost[e])
            nxt = np.minimum(FMAX_N, self.fn[e]*new)
            if np.allclose(cur, nxt):
                continue                                   # all at FMAX_N already
            p_cur, p_new = damage_prob(cur, self.hazard), damage_prob(nxt, self.hazard)
            if p_new > max(EPS, p_cur)+1e-4:
                self.boost_rejected[e] += 1
                self.at_limit[e] = True
                continue
            self.boost[e] = new
            self.boost_tick[e, idx] = self.tick
            self.boosts[e] += 1
            if self.first_boost[e] < 0:
                self.first_boost[e] = self.tick
            self.boost_finger[e].append((int(self.tick-max(self.lift_tick0, 0)), self.fingers[j], round(float(r[j]), 3)))

    def aborted_first(self, e) -> bool:
        return bool(self.abort[e] >= 0 and (self.loss[e] < 0 or self.abort[e] <= self.loss[e]))

    def summary(self, e) -> dict:
        rel = (lambda t: int(t-self.lift_tick0) if t >= 0 and self.lift_tick0 >= 0 else None)
        mode = 'moduleB_fb_finger' if self.finger else 'moduleB_fb_slip' if self.slip else 'moduleB_fb'
        return dict(mode=mode, mass_hat_kg=round(self.mass_hat, 4),
                    allocated=self.alloc[e] is not None, solves=int(self.solves[e]), solve_fail=int(self.solve_fail[e]),
                    infeasible_solves=int(self.infeasible[e]), damage_prob_bound=None if np.isnan(self.p_last[e])
                    else round(float(self.p_last[e]), 4),
                    final_forces={f: round(float(self.targets[f][e]), 3) for f in self.fingers},
                    max_forces={f: round(float(self.max_target[e, i]), 3) for i, f in enumerate(self.fingers)},
                    mu_factor=round(float(self.k[e]), 3), corrections=int(self.corrections[e]),
                    rejected=int(self.rejected[e]), at_limit=bool(self.at_limit[e]), r_max=round(float(self.r_max[e]), 3),
                    first_trigger_tick=rel(self.first_trigger[e]), abort_tick=rel(self.abort[e]),
                    loss_tick=rel(self.loss[e]), abort=self.aborted_first(e),
                    r_max_finger={f: round(float(self.r_max_f[e, i]), 3) for i, f in enumerate(self.fingers)},
                    boosts=int(self.boosts[e]), boost_rejected=int(self.boost_rejected[e]),
                    first_boost_tick=rel(self.first_boost[e]),
                    boost_factor={f: round(float(self.boost[e, i]), 3) for i, f in enumerate(self.fingers)},
                    boost_events=self.boost_finger[e][:20])


@contextlib.contextmanager
def staged_lift(sc, loop: FBLoop):
    """Replace the episode's one-stage lift by lift_profile (sc.step / sc.ik wrapped, grasp/episode.PHASE_TICKS['lift']
    set to the staged length) for one episode."""
    from risk_mvp.grasp import episode as GE
    orig_ik, orig_step, orig_ticks = sc.ik, sc.step, GE.PHASE_TICKS['lift']
    st = dict(last_ik=None, i=0, q_from=None, q_to=None)

    def ik(*a, **kw):
        out = orig_ik(*a, **kw)
        st['last_ik'] = np.asarray(out[0], float)
        return out

    def step(target, ticks=1):
        if loop.phase == 'lift':
            st['i'] += 1
            if st['i'] == 1:
                st['q_from'], st['q_to'] = np.asarray(sc.target[:, :6], float).copy(), st['last_ik']
            target = np.array(target, float, copy=True)
            target[:, :6] = st['q_from']+lift_profile(st['i'])*(st['q_to']-st['q_from'])
        return orig_step(target, ticks)
    sc.ik, sc.step = ik, step
    GE.PHASE_TICKS['lift'] = int(sum(LIFT_STAGES))
    try:
        yield
    finally:
        GE.PHASE_TICKS['lift'] = orig_ticks
        for name in ('ik', 'step'):                 # back to the class methods
            sc.__dict__.pop(name, None)


def install():
    """Add the hold modes to harness (this process only): eval_stages --hold moduleB_fb / moduleB_fb_slip /
    moduleB_fb_finger --astra
    <astra_props.json> --damage. Outcome 'abort' as described above."""
    from risk_mvp.frontend import harness as H
    if getattr(H, '_slip_reflex', False):
        return
    H._slip_reflex = True
    H.HOLD_MODES = tuple(H.HOLD_MODES)+FB_MODES
    H.OUTCOMES = tuple(H.OUTCOMES)+('abort',)
    base_outcome, Base = H.outcome_of, H.SimRunner

    def outcome_of(row):
        o = base_outcome(row)
        return 'abort' if row.get('fb_abort') and o in ('lost_lift', 'lost_hold', 'no_lift', 'lost_close') else o

    class FBRunner(Base):
        def __init__(self, oid, lays, backend='gpu', hold='sufficient', hold_k=H.HOLD_K, damage=False, astra=None,
                     trace=False):
            self.fb = hold if hold in FB_MODES else None
            if self.fb and astra is None:
                raise ValueError(f'{hold} needs the Astra estimate (--astra)')
            super().__init__(oid, lays, backend=backend, hold='plan' if self.fb else hold, hold_k=hold_k,
                             damage=damage, astra=astra, trace=trace)
            if self.fb:
                self.hold_name = hold

        def run(self, plans, on_phase_end=None):
            if not self.fb:
                return super().run(plans, on_phase_end)
            from risk_mvp.grasp import episode as GE
            orig = GE.run_grasp_episode
            runner = self
            info = getattr(self.sc, 'info', None)
            com = np.asarray(info['mesh'].convex_hull.center_mass, float) if info and 'mesh' in info else None

            def wrapped(sc, spec, rel, quats, fingers=None, targets=None, on_tick=None, **kw):
                loop = FBLoop(sc, fingers, targets, runner.astra['mass_kg'], object_hazard(runner.astra['safe_force_N']),
                              slip=runner.fb == 'moduleB_fb_slip', com_obj=com,
                              finger=runner.fb == 'moduleB_fb_finger')

                def tick(c, phase, att):
                    loop.update(c, phase, att)
                    if on_tick is not None:
                        on_tick(c, phase, att)
                ctx = staged_lift(sc, loop) if loop.slip or loop.finger else contextlib.nullcontext()
                with ctx:
                    rows, extra = orig(sc, spec, rel, quats, fingers=fingers, targets=targets, on_tick=tick, **kw)
                for e, row in enumerate(rows):
                    row['force_module'] = loop.summary(e)
                    row['fb_abort'] = loop.aborted_first(e)
                return rows, extra
            GE.run_grasp_episode = wrapped
            try:
                return super().run(plans, on_phase_end)
            finally:
                GE.run_grasp_episode = orig

    H.outcome_of, H.SimRunner = outcome_of, FBRunner
