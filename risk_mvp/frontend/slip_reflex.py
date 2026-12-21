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
Fixes of task censor-C (2026-12-20; every mode), after its run showed the allocator, not the belief, deciding:
  two fingers  two point contacts cannot resist the torque about the line through them, so every pinch was
             infeasible (forces pushed to FMAX_N or left at the floor). With two pressing fingers the gravity wrench
             is applied at the COM projected onto that line: the torque about the grip line is left to the
             fingertips' torsional friction (soft pads), which the point-contact model has no term for.
  close      before the allocator is built the fingers closed at the plan's forces (2 N on a 0.5 N paper cup). Now
             every finger starts at min(plan force, the belief's safe force): the force whose hazard is the
             per-finger share of the budget, -ln(1 - EPS) / n.
  floor      the per-finger floor is min(MIN_N, that safe force) instead of MIN_N (0.3 N broke crisps).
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
Tactile ratio control ('moduleB_fb_tac' = ForceBelief, 'tacdex' = the same without the belief; user, 2026-12-21):
  rules      as the real robot (real_risk.py): friction estimate MU_HAT, hard cone MU_HAT x (1 - SLIP_RESERVE), soft
             margin MU_HAT / SOFT_SAFETY; the allocator penalises the damage hazard ('risk_penalty') instead of a hard
             EPS budget, so it always returns a grip that holds and reports the damage probability it takes.
  ratio      TacDexGrasp-style (arXiv 2603.07040): every tick, each pressing finger in contact must keep its measured
             tangential / normal force <= TAC_RATIO = MU_HAT x (1 - SLIP_RESERVE): a lower bound on its normal force,
             the max of tangential / TAC_RATIO over the last TAC_WINDOW ticks (<= FMAX_N), and the allocator re-solves
             with it (every finger changes to keep the balance). No slip detection, no abort. Before the lift the
             bound is the measured load too (it is ~0 on the table).
  tacdex     the allocator without the damage term ('tactile'), the plan's close forces, floor MIN_N: TacDexGrasp's
             controller on PoseCoder's grasp; the damage probability is still computed under the belief, not used.
  Both use the staged lift.
Per-finger reflex ('moduleB_fb_finger', task grasp-AL), during the lift and the hold, same staged lift, no abort.
Every force comes from the allocator:
  solve      the allocator re-solves every tick (not every ALLOC_EVERY) with the current object orientation.
  observe    each pressing finger's own friction use r_j = tangential / normal (in contact, fn > FN_MIN). Task AK
             offline: the finger that later slid off was above 0.54 five ticks before in 52% of the cases, while
             a finger of a grasp that held reached its 0.54 in 20% (the max over fingers caught 13%).
  tighten    r_j > R_FINGER: a lower bound on that finger's normal force, TIGHTEN x its current allocation (<= FMAX_N),
             is added to the allocator (FloorAllocator: risk_mvp/allocator.Allocator plus fn >= floor, the locked
             file is not edited) and it re-solves at once: the allocator sets every finger, so the others change to
             keep the object in balance. The bound stays for the rest of the grasp; a finger is tightened again only
             after TIGHTEN_COOLDOWN ticks (the force controller's time to follow).
  limit      the new solution is taken only if the damage probability of its forces under the belief
             (1 - exp(-sum_j H(f_j + MARGIN_N)), per finger region) stays <= max(EPS, that of the current forces):
             else the bound is dropped, the env is 'at limit' (logged; no abort in this mode).
Belief quantile in the allocator ('moduleB_fb_q', 'moduleB_fb_q_slip'; task censor-G, user 2026-12-21: keep the
allocator, no 5 % gate, no force-ratio reflex):
  belief     the log-normal of the Astra / translator props (median sqrt(lo x hi), sigma_log): Q_FLOOR-quantile
             q_lo and Q_CAP-quantile q_hi of the object's damage threshold (P(break) under the belief 10 % / 20 %).
  allocator  FloorAllocator, 'risk_penalty' (the hazard is a cost, no budget), the real robot's rules (as the tac
             modes), solved every tick. Lower bound per pressing finger: q_lo x the plan's force ratio (finger / the
             largest plan force, the thumb in a thumb grasp), x the slip scale below. Upper bound fmax: q_hi per finger
             (<= FMAX_N). The close starts at those lower bounds; then the allocator adds force where the balance and
             the friction cones need it, never above q_hi. A grasp it cannot balance within q_hi is logged
             (first_infeasible) and the least-slack solution is used.
  slip       measured in both, acted on in '_slip' only, lift and hold: the points of the object where the fingers touched at the first lift tick
             (object frame) are followed in the wrist frame; a displacement > SLIP_MM since the reference (and
             SLIP_COOLDOWN ticks since the last tighten): every lower bound x SLIP_STEP (at most to q_hi), the
             allocator re-solves at once, the reference is taken again. Logged: slip_max_mm, tightens, slip_events.
  Both use the staged lift.
"""
from __future__ import annotations

import contextlib
from typing import Optional

import numpy as np

FB_MODES = ('moduleB_fb', 'moduleB_fb_slip', 'moduleB_fb_finger', 'moduleB_fb_tac', 'tacdex', 'moduleB_fb_q',
            'moduleB_fb_q_slip', 'tacdexgrasp')          # tacdexgrasp: the baseline of tacdexgrasp.py (no Astra)
TAC_MODES = ('moduleB_fb_tac', 'tacdex')
Q_MODES = ('moduleB_fb_q', 'moduleB_fb_q_slip')
MU_HAT, MIN_SAFETY, SAFETY = .5, 1.3, 2.          # eval_seq's defaults
EPS, MARGIN_N, MASS_MARGIN, FMAX_N, SIGMA = .05, .1, .1, 25., .5
MIN_N = .3                         # every finger at least this (keeps contact; moduleb.MIN_N)
ALLOC_EVERY, PRELOAD_TICKS = 4, 30
R_TARGET, STEP_MAX, K_MIN, FN_MIN, ABORT_TICKS = .45, 1.3, .2, .05, 3
LIFT_STAGES, LIFT_FRAC1 = (30, 30, 60), .1
R_FINGER, TIGHTEN, TIGHTEN_COOLDOWN = .55, 1.3, 3
SLIP_RESERVE, SOFT_SAFETY, TAC_WINDOW = .2, 2., 3
TAC_RATIO = MU_HAT*(1-SLIP_RESERVE)
Q_FLOOR, Q_CAP, SLIP_MM, SLIP_STEP, SLIP_COOLDOWN = .1, .2, 2., 1.1, 5
G = 9.81


def object_hazard(safe_force_N, k: int = 1, sigma: float = SIGMA) -> np.ndarray:
    from risk_mvp.prior import lognormal_hazard
    lo, hi = (float(x) for x in safe_force_N)
    return lognormal_hazard(np.full(k, np.sqrt(max(lo, 1e-3)*max(hi, 1e-3))), np.full(k, float(sigma)))


def safe_force(hazard_row, n: int, eps: float = EPS) -> float:
    """The force (N) whose hazard is a finger's share -ln(1 - eps) / n of the damage budget (allocator GRID_N)."""
    from risk_mvp.allocator import GRID_N
    h = np.maximum.accumulate(np.asarray(hazard_row, float))
    b = -np.log(1-eps)/max(int(n), 1)
    if h[-1] <= b:
        return float(GRID_N[-1])
    return float(np.interp(b, h, GRID_N))


def belief_quantile(safe_force_N, sigma: float, q: float) -> float:
    """The q-quantile (N) of the log-normal damage threshold: median sqrt(lo x hi), log-sd sigma."""
    from scipy.stats import norm
    lo, hi = (max(float(x), 1e-3) for x in safe_force_N)
    return float(np.sqrt(lo*hi)*np.exp(float(sigma)*float(norm.ppf(q))))


class SlipMeter:
    """Slip of the object in the hand: the object-frame points touched at the first lift tick, followed in the wrist
    frame. update() -> (mm since the reference, mm since the first lift tick) per env."""

    def __init__(self, E):
        self.anchor, self.ref, self.first = [None]*E, [None]*E, [None]*E

    @staticmethod
    def _hand(pts, center, R, wp, Rw):
        return (pts@R.T+center-wp)@Rw

    def update(self, e, pts_world, center, R, wp, Rw):
        if self.anchor[e] is None:
            pts = np.asarray(pts_world, float).reshape(-1, 3) if len(pts_world) else center[None]
            self.anchor[e] = (pts-center)@R
            self.ref[e] = self._hand(self.anchor[e], center, R, wp, Rw)
            self.first[e] = self.ref[e].copy()
            return 0., 0.
        now = self._hand(self.anchor[e], center, R, wp, Rw)
        self._now = now
        return (1000*float(np.linalg.norm(now-self.ref[e], axis=1).max()),
                1000*float(np.linalg.norm(now-self.first[e], axis=1).max()))

    def rebase(self, e):
        self.ref[e] = self._now.copy()


def grip_com(pos, com=None):
    """Two contacts: the COM projected onto the line through them (object frame), so the gravity torque about the
    grip line, which two point contacts cannot resist, is not asked of the allocator."""
    p = np.asarray(pos, float)
    c = np.zeros(3) if com is None else np.asarray(com, float)
    if len(p) != 2:
        return com
    u = p[1]-p[0]
    L = float(np.linalg.norm(u))
    if L < 1e-6:
        return com
    u = u/L
    return p[0]+float((c-p[0])@u)*u


def damage_prob(forces, hazard, margin: float = MARGIN_N) -> float:
    """1 - exp(-sum_j H_j(f_j + margin)): the belief's damage probability of per-finger normal forces."""
    from risk_mvp.allocator import GRID_N
    h = np.asarray(hazard, float)
    s = sum(float(np.interp(float(f)+margin, GRID_N, h[j])) for j, f in enumerate(forces))
    return float(1-np.exp(-s))


_FLOOR_CLS = None


def floor_allocator():
    """risk_mvp/allocator.Allocator with a per-finger lower bound on the normal force (fn >= floor, a parameter, so
    the problem stays DPP); the class is built here so the locked allocator.py is not edited."""
    global _FLOOR_CLS
    if _FLOOR_CLS is None:
        import cvxpy as cp
        from risk_mvp.allocator import Allocator

        class FloorAllocator(Allocator):
            def __init__(self, contacts, n_regions, **kw):
                super().__init__(contacts, n_regions, **kw)
                n = len(contacts.pos)
                self.fn_lb = cp.Parameter(n, nonneg=True)
                self.fn_lb.value = np.zeros(n)
                extra = [self.fn_expr >= self.fn_lb]
                self.prob_first = cp.Problem(self.prob_first.objective, list(self.prob_first.constraints)+extra)
                self.prob = cp.Problem(self.prob.objective, list(self.prob.constraints)+extra)

            def solve(self, *a, floor=None, **kw):
                n = len(self.c.pos)
                self.fn_lb.value = np.zeros(n) if floor is None else np.asarray(floor, float).copy()
                return super().solve(*a, **kw)
        _FLOOR_CLS = FloorAllocator
    return _FLOOR_CLS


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
                 finger: bool = False, tac: Optional[str] = None, q: Optional[str] = None, props: Optional[dict] = None):
        from risk_mvp.grasp.episode import RAMP_TICKS
        self.sc, self.fingers, self.targets = sc, tuple(fingers), targets
        self.mass_hat, self.slip, self.finger = float(mass_hat), bool(slip), bool(finger)
        assert tac in (None,)+TAC_MODES, tac
        assert q in (None,)+Q_MODES, q
        self.tac, self.q = tac, q
        self.q_slip = q == 'moduleB_fb_q_slip'
        self.belief = tac != 'tacdex'
        h = np.asarray(hazard, float).reshape(-1, np.asarray(hazard).shape[-1])
        self.hazard = np.repeat(h[:1], len(self.fingers), 0)          # the object's curve, once per finger
        self.com = com_obj
        self.ramp_ticks = RAMP_TICKS
        E = self.E = sc.E
        n = len(self.fingers)
        self.safe = np.array([safe_force(self.hazard[i], n) for i in range(n)])      # per finger (task censor-C)
        self.min_n = np.minimum(MIN_N, self.safe) if self.belief else np.full(n, MIN_N)
        for i, f in enumerate(self.fingers):                 # the close: never above the belief's safe force
            if self.belief and not q:
                targets[f][:] = np.minimum(np.asarray(targets[f], float), np.maximum(self.safe[i], FN_MIN))
        if q:                                   # the belief's quantiles: lower bounds and cap (task censor-G)
            E, n = sc.E, len(self.fingers)
            sig = float(props.get('sigma_log', SIGMA))
            self.q_lo = min(FMAX_N, belief_quantile(props['safe_force_N'], sig, Q_FLOOR))
            self.q_hi = max(self.q_lo, min(FMAX_N, belief_quantile(props['safe_force_N'], sig, Q_CAP)))
            plan = np.stack([np.asarray(targets[f], float) for f in self.fingers], 1).reshape(E, n)
            ratio = plan/np.maximum(plan.max(1, keepdims=True), 1e-9)
            self.base_floor = self.q_lo*ratio                           # (E, n)
            self.min_n = np.zeros(n)
            for i, f in enumerate(self.fingers):
                targets[f][:] = self.base_floor[:, i]
            self.slip_scale = np.ones(E)
            self.meter = SlipMeter(E)
            self.slip_last = np.full(E, -10**6)
            self.slip_max = np.zeros(E)
            self.slip_events = [[] for _ in range(E)]
        self.start = np.stack([np.asarray(targets[f], float).copy() for f in self.fingers], 1)   # close forces
        self.com_e = [None]*E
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
        self.floor = np.zeros((E, n))              # per-finger lower bound in the allocator (moduleB_fb_finger)
        self.tight_tick = np.full((E, n), -10**6)
        self.tightens = np.zeros(E, int)
        self.tighten_rejected = np.zeros(E, int)
        self.first_tighten = np.full(E, -1)
        self.tighten_events = [[] for _ in range(E)]   # (lift tick, finger, r_j, new bound N)
        self.r_max_f = np.zeros((E, n))            # per-finger friction use before the first loss
        self.ft_hist = [[] for _ in range(E)]       # tac modes: the last TAC_WINDOW measured tangential forces
        self.tac_floor_max = np.zeros((E, n))
        self.first_infeasible = [None]*E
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
        self.com_e[e] = grip_com(pos, self.com) if n == 2 else self.com
        cls = floor_allocator() if self.finger or self.tac or self.q else Allocator
        mode = 'risk_penalty' if self.q else 'risk' if not self.tac else 'risk_penalty' if self.belief else 'tactile'
        self.alloc[e] = cls(Contacts(np.array(pos), np.array(nrm), np.arange(n), list(self.fingers)), n,
                                  mode=mode)
        self.t0[e] = self.tick

    def _solve(self, e, R, k: float, floor=None) -> Optional[dict]:
        from risk_mvp.allocator import gravity_wrench
        w = gravity_wrench(self.mass_hat*(1+MASS_MARGIN), R[e], com=self.com_e[e])
        kw = dict(floor=self.floor[e] if floor is None else floor) if self.finger or self.tac or self.q else {}
        fmax = self.q_hi if self.q else FMAX_N
        if self.tac or self.q:                             # the real robot's rules
            kw.update(mu=MU_HAT, safety=SOFT_SAFETY, slip_reserve=SLIP_RESERVE)
        else:
            kw.update(mu=MU_HAT*k/MIN_SAFETY, safety=max(1., SAFETY/MIN_SAFETY))
        try:
            rep = self.alloc[e].solve(w_ext=w, fmax=fmax, margin=MARGIN_N, **kw, hazard=self.hazard, eps=EPS)
        except Exception:                                  # noqa: BLE001  (solver failure: keep the last forces)
            self.solve_fail[e] += 1
            return None
        self.solves[e] += 1
        if rep.get('f') is None or not np.all(np.isfinite(rep['fn'])):
            self.solve_fail[e] += 1
            return None
        if not rep['feasible']:
            self.infeasible[e] += 1
            if self.first_infeasible[e] is None:
                inf = rep.get('infeasible') or {}
                self.first_infeasible[e] = dict(tick=int(self.tick), phase=self.phase,
                                                eq_slack=round(float(rep['eq_slack']), 4),
                                                risk_slack=round(float(rep['risk_slack']), 4),
                                                missing_wrench=np.round(inf.get('missing_wrench', []), 4).tolist())
        if self.tac and 'damage_prob_bound' not in rep:   # tacdex: the belief's damage probability, logged only
            rep['damage_prob_bound'] = damage_prob(rep['fn'], self.hazard)
        return rep

    def _tac_floor(self, e, has, fn, ft):
        """TacDexGrasp-style bound: normal >= measured tangential / TAC_RATIO (max over the last TAC_WINDOW ticks)."""
        ok = has & (fn > FN_MIN)
        need = np.where(ok, np.asarray(ft, float)/TAC_RATIO, 0.)
        h = self.ft_hist[e]
        h.append(need)
        del h[:-TAC_WINDOW]
        floor = np.minimum(np.max(h, 0), FMAX_N)
        self.tac_floor_max[e] = np.maximum(self.tac_floor_max[e], floor)
        return floor

    def _take(self, e, rep):
        self.fn[e] = [max(self.min_n[i], rep['finger_normal'][f]) for i, f in enumerate(self.fingers)]
        self.p_last[e] = rep.get('damage_prob_bound', np.nan)

    # ------------------------------------------------------------ on_tick
    def update(self, c, phase, all_touch_tick):
        n_prev = self.tick                       # hand ticks before this one (the episode's tick_no)
        self.tick += 1
        self.phase = phase
        if phase == 'lift' and self.lift_tick0 < 0:
            self.lift_tick0 = self.tick
        center, R = self.sc.object_pose()
        self._wrist = None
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
            due = self.finger or bool(self.tac) or bool(self.q) or (self.tick-self.t0[e]) % ALLOC_EVERY == 0
            if self.tac:
                self.floor[e] = self._tac_floor(e, has[e], fn[e], ft[e])
            if self.q:
                if lifting:                     # slip measured in both, tightened in '_slip' only
                    self._slip_tighten(e, c, has[e], center, R)
                self.floor[e] = np.minimum(self.base_floor[e]*self.slip_scale[e], self.q_hi)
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
                if self._finger_reflex(e, R, has[e], fn[e], ft[e]):
                    due = False                          # just solved with the new bound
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
                    self.targets[f][e] = self.start[e, i]+a*(self.fn[e, i]-self.start[e, i])
                    self.max_target[e, i] = max(self.max_target[e, i], self.targets[f][e])

    def _slip_tighten(self, e, c, has, center, R):
        """'moduleB_fb_q_slip': lower bounds x SLIP_STEP after SLIP_MM of slip in the hand (at most to q_hi)."""
        from risk_mvp.scene import quat_to_mat
        if self._wrist is None:
            wp, wq = self.sc.wrist_pose()
            self._wrist = (np.asarray(wp, float), quat_to_mat(np.asarray(wq, float)))
        wp, Rw = self._wrist
        pts = [np.asarray(c[f]['point'][e], float) for i, f in enumerate(self.fingers) if has[i]]
        d, total = self.meter.update(e, pts, center[e], R[e], wp[e], Rw[e])
        self.slip_max[e] = max(self.slip_max[e], total)
        room = float(np.max(self.base_floor[e]))*self.slip_scale[e] < self.q_hi-1e-9
        if self.q_slip and d > SLIP_MM and self.tick-self.slip_last[e] >= SLIP_COOLDOWN and room:
            self.slip_scale[e] *= SLIP_STEP
            self.slip_last[e] = self.tick
            self.meter.rebase(e)
            lt = int(self.tick-max(self.lift_tick0, 0))
            self.slip_events[e].append((lt, round(d, 2), round(float(self.slip_scale[e]), 3)))

    def _finger_reflex(self, e, R, has, fn, ft) -> bool:
        """Tighten the slipping fingers through the allocator; True if a new solution was taken."""
        ok = has & (fn > FN_MIN)
        r = np.where(ok, ft/np.maximum(fn, 1e-9), 0.)
        floor = self.floor[e].copy()
        hit = []
        for j in np.flatnonzero(r > R_FINGER):
            if self.tick-self.tight_tick[e, j] < TIGHTEN_COOLDOWN:
                continue
            lb = min(FMAX_N, TIGHTEN*self.fn[e, j])
            if lb > floor[j]+1e-9:
                floor[j] = lb
                hit.append(j)
        if not hit:
            return False
        rep = self._solve(e, R, self.k[e], floor=floor)
        p_cur = damage_prob(self.fn[e], self.hazard)
        if rep is None or damage_prob([max(self.min_n[i], rep['finger_normal'][f]) for i, f in enumerate(self.fingers)],
                                      self.hazard) > max(EPS, p_cur)+1e-4:
            self.tighten_rejected[e] += 1
            self.at_limit[e] = True
            return False                                   # the tick's regular solve restores the kept bounds
        self.floor[e] = floor
        self.tight_tick[e, hit] = self.tick
        self.tightens[e] += 1
        if self.first_tighten[e] < 0:
            self.first_tighten[e] = self.tick
        lt = int(self.tick-max(self.lift_tick0, 0))
        self.tighten_events[e] += [(lt, self.fingers[j], round(float(r[j]), 3), round(float(floor[j]), 3)) for j in hit]
        self._take(e, rep)
        return True

    def aborted_first(self, e) -> bool:
        return bool(self.abort[e] >= 0 and (self.loss[e] < 0 or self.abort[e] <= self.loss[e]))

    def summary(self, e) -> dict:
        rel = (lambda t: int(t-self.lift_tick0) if t >= 0 and self.lift_tick0 >= 0 else None)
        mode = self.q or self.tac or ('moduleB_fb_finger' if self.finger else 'moduleB_fb_slip' if self.slip
                                      else 'moduleB_fb')
        extra = {}
        if self.q:
            extra = dict(q_lo_N=round(self.q_lo, 3), q_hi_N=round(self.q_hi, 3),
                         slip_max_mm=round(float(self.slip_max[e]), 2), slip_scale=round(float(self.slip_scale[e]), 3),
                         slip_tightens=len(self.slip_events[e]), slip_events=self.slip_events[e][:20])
        extra.update(tac_floor_max={f: round(float(self.tac_floor_max[e, i]), 3) for i, f in enumerate(self.fingers)},
                     first_infeasible=self.first_infeasible[e])
        return dict(mode=mode, **extra, mass_hat_kg=round(self.mass_hat, 4),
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
                    tightens=int(self.tightens[e]), tighten_rejected=int(self.tighten_rejected[e]),
                    first_tighten_tick=rel(self.first_tighten[e]),
                    force_floor={f: round(float(self.floor[e, i]), 3) for i, f in enumerate(self.fingers)},
                    tighten_events=self.tighten_events[e][:20])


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
            if self.fb and self.fb != 'tacdexgrasp' and astra is None:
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
                if runner.fb == 'tacdexgrasp':
                    return tdg_episode(orig, sc, spec, rel, quats, fingers, targets, on_tick, **kw)
                loop = FBLoop(sc, fingers, targets, runner.astra['mass_kg'],
                              object_hazard(runner.astra['safe_force_N'], sigma=float(runner.astra.get('sigma_log', SIGMA))),
                              slip=runner.fb == 'moduleB_fb_slip', com_obj=com,
                              finger=runner.fb == 'moduleB_fb_finger',
                              tac=runner.fb if runner.fb in TAC_MODES else None,
                              q=runner.fb if runner.fb in Q_MODES else None, props=runner.astra)

                def tick(c, phase, att):
                    loop.update(c, phase, att)
                    if on_tick is not None:
                        on_tick(c, phase, att)
                ctx = staged_lift(sc, loop) if loop.slip or loop.finger or loop.tac or loop.q else contextlib.nullcontext()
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


def tdg_episode(orig, sc, spec, rel, quats, fingers, targets, on_tick, **kw):
    """One episode with the TacDexGrasp baseline (tacdexgrasp.py): force-vector contacts, the staged lift."""
    from risk_mvp.frontend import tacdexgrasp as TDG
    loop = TDG.TDGLoop(sc, fingers, targets)

    def tick(c, phase, att):
        loop.update(c, phase, att)
        if on_tick is not None:
            on_tick(c, phase, att)
    undo = TDG.patch_scene(sc)
    try:
        with staged_lift(sc, loop):
            rows, extra = orig(sc, spec, rel, quats, fingers=fingers, targets=targets, on_tick=tick, **kw)
    finally:
        undo()
    for e, row in enumerate(rows):
        row['force_module'] = loop.summary(e)
        row['fb_abort'] = False
    return rows, extra
