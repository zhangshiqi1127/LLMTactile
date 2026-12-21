"""Baseline TacDexGrasp (Ke et al., arXiv 2603.07040), as the paper describes it, on PoseCoder's grasp (user,
2026-12-21: no code of the paper is public; the grasp pose is PoseCoder's, the force controller the paper's).

Hold mode 'tacdexgrasp' of slip_reflex.install (eval_stages --hold tacdexgrasp; no --astra: the method knows nothing
of the object). Everything below is the paper's Sec. III-C / III-D and Algorithm 1 unless marked NOT IN THE PAPER.

  grasping   Algorithm 1 lines 4-9 (prediction and grasping stages: the network's pre-grasp and squeeze) are
             PoseCoder's grasp, close forces included (the plan's, e.g. thumb 2 N / index 1 N / middle 1 N; task tdg-B,
             user 2026-12-21). Task tdg-A held the touching fingers at the episode's light touch (TOUCH_N 0.2 N)
             instead: the thumb bounced off in the close (apple 23 / 24 lost there) and nothing was lifted, so the
             estimates never grew. No force estimation and no SOCP before the transport (they are inside its loop).
  transport  lines 10-17, from the first lift tick to the end of the hold, at TACTILE_HZ (30 Hz, the paper's tactile
             rate; the targets are held between updates; the simulator's 60 Hz finger force loop tracks them):
    read     per finger in contact: inward normal n_i, measured force f_real_i on the object (normal and tangential).
    update   mu_hat = mean_i |f_t,i| / f_n,i (eq. 6); max sliding-window filter -> mu_tilde. G_hat = g / (g + a) x
             sum_i f_real_i (world, eq. 7), a = the wrist's vertical acceleration (hand kinematics); mean sliding-
             window filter -> G_tilde. Both windows start filled with the initial estimates MU_INIT = 0.4 and
             G_INIT = 20 g (the paper's "initial estimates").
    SOCP     min ||sum_i J_i^T f_i - G_tilde||^2 + BETA1 ||f - f_prev||^2 + BETA2 ||f||^2 over the local forces
             f_i = (normal, d, c), s.t. gamma_low,i <= f_i,1 <= GAMMA_UP, f_i,2^2 + f_i,3^2 <= mu_tilde^2 f_i,1^2
             (eqs. 1-4), gamma_low,i = |f_t,i measured| / mu_tilde (eq. 5). Forces only: no torque term (the
             paper's point). Clarabel, as the paper (here through cvxpy; the paper uses qpsolvers).
    control  the solved normal components are the fingers' force targets ("only the normal components are directly
             regulated", Sec. III-C), tracked by the simulator's finger force controller (risk_mvp/force_ctrl:
             joint-position targets through the contact Jacobian with a PI on the force error), the same tracker
             every method in this evaluation uses, in place of the paper's eq. 8 PID on the LEAP hand.
  NOT IN THE PAPER (values it does not give; chosen once, the same for every object): BETA1, BETA2, the window
             length WINDOW, the acceleration filter. GAMMA_UP: the paper's 2.5 N is the LEAP hand's limit; here the
             evaluation's finger limit FMAX_N (as every method). The lift is the evaluation's (staged lift, as ours).
Fragility is not part of the method: the damage judge of the evaluation still runs (--damage).
"""
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

MU_INIT, G_INIT_KG, G = .4, .02, 9.81
TACTILE_HZ, CTRL_HZ = 30, 60
BETA1, BETA2, WINDOW = .1, .01, 5          # NOT IN THE PAPER (see the docstring)
GAMMA_UP = 25.                             # = slip_reflex.FMAX_N
FN_MIN = .05


def contacts_with_force(sc):
    """scene.finger_contacts plus 'force' (E, 3): the summed world force of the finger on the object (the locked
    scene.py gives only its normal and tangential magnitudes). Same computation as scene.finger_contacts."""
    from risk_mvp.scene import cpu
    out = sc._tdg_finger_contacts()
    c = sc.robot.get_contacts(is_padded=True)
    a, b = cpu(c['link_a']).astype(int), cpu(c['link_b']).astype(int)
    valid = cpu(c['valid_mask']).astype(bool)
    fa = cpu(c['force_a'])
    obj = sc.obj_link
    on_obj = np.where((a == obj)[..., None], fa, -fa)
    for f, link in sc.finger_link.items():
        m = valid & (((a == link.idx) & (b == obj)) | ((b == link.idx) & (a == obj)))
        out[f]['force'] = (on_obj*m[..., None]).sum(1)
    return out


def tangent_frame(n):
    """(3, 3) columns [n, d, c] with n = d x c (eq. 2)."""
    n = np.asarray(n, float)
    n = n/max(np.linalg.norm(n), 1e-9)
    a = np.array([1., 0, 0]) if abs(n[0]) < .9 else np.array([0, 1., 0])
    d = np.cross(a, n)
    d /= np.linalg.norm(d)
    c = np.cross(n, d)
    return np.stack([n, d, c], 1)


class SOCP:
    """Eqs. 1-4 for m contacts, built once per m (cvxpy DPP), solved with Clarabel."""
    _cache = {}

    def __init__(self, m: int):
        import cvxpy as cp
        self.m = m
        self.f = cp.Variable((m, 3))
        self.R = [cp.Parameter((3, 3)) for _ in range(m)]
        self.G = cp.Parameter(3)
        self.prev = cp.Parameter((m, 3))
        self.mu = cp.Parameter(nonneg=True)
        self.lo = cp.Parameter(m, nonneg=True)
        self.up = cp.Parameter(nonneg=True)
        wsum = sum(self.R[i]@self.f[i] for i in range(m))
        obj = cp.sum_squares(wsum-self.G)+BETA1*cp.sum_squares(self.f-self.prev)+BETA2*cp.sum_squares(self.f)
        cons = [self.f[:, 0] >= self.lo, self.f[:, 0] <= self.up]
        cons += [cp.norm(self.f[i, 1:]) <= self.mu*self.f[i, 0] for i in range(m)]
        self.prob = cp.Problem(cp.Minimize(obj), cons)

    @classmethod
    def get(cls, m):
        if m not in cls._cache:
            cls._cache[m] = SOCP(m)
        return cls._cache[m]

    def solve(self, frames, G_tilde, prev_local, mu, lo, up=GAMMA_UP):
        for i in range(self.m):
            self.R[i].value = frames[i]
        self.G.value = np.asarray(G_tilde, float)
        self.prev.value = np.asarray(prev_local, float)
        self.mu.value = float(mu)
        self.lo.value = np.minimum(np.asarray(lo, float), up)
        self.up.value = float(up)
        self.prob.solve(solver='CLARABEL')
        if self.f.value is None:
            raise ValueError(self.prob.status)
        f = self.f.value
        res = float(np.linalg.norm(sum(frames[i]@f[i] for i in range(self.m))-self.G.value))
        return f, res


class TDGLoop:
    """TacDexGrasp for the E envs of one episode; update() is the episode's on_tick (edits targets in place)."""

    def __init__(self, sc, fingers, targets: dict):
        self.sc, self.fingers, self.targets = sc, tuple(fingers), targets     # grasping stage: the plan's forces
        E = self.E = sc.E
        n = len(self.fingers)
        self.mu_win = [deque([MU_INIT]*WINDOW, maxlen=WINDOW) for _ in range(E)]
        self.G_win = [deque([np.array([0., 0., G_INIT_KG*G])]*WINDOW, maxlen=WINDOW) for _ in range(E)]
        self.f_prev = np.zeros((E, n, 3))                    # world force vectors of the last solution
        self.tick = 0
        self.every = max(1, CTRL_HZ//TACTILE_HZ)
        self.z = deque(maxlen=3)                             # wrist heights, 60 Hz
        self.a = np.zeros(E)
        self.solves = np.zeros(E, int)
        self.fail = np.zeros(E, int)
        self.res_max = np.zeros(E)
        self.mu_last = np.full(E, MU_INIT)
        self.G_last = np.full(E, G_INIT_KG*G)
        self.mu_max = np.full(E, MU_INIT)
        self.G_max = np.full(E, G_INIT_KG*G)
        self.lo_max = np.zeros((E, n))
        self.max_target = np.zeros((E, n))
        self.lift_tick0 = -1
        self.loss = np.full(E, -1)
        self.phase = None

    def _accel(self):
        wp, _ = self.sc.wrist_pose()
        self.z.append(np.asarray(wp, float)[:, 2].copy())
        if len(self.z) == 3:
            self.a = (self.z[2]-2*self.z[1]+self.z[0])*CTRL_HZ**2

    def update(self, c, phase, all_touch_tick):
        self.tick += 1
        self.phase = phase
        transport = phase in ('lift', 'hold')
        if not transport:
            return
        if self.lift_tick0 < 0:
            self.lift_tick0 = self.tick
        self._accel()
        has = np.stack([np.asarray(c[f]['has'], bool) for f in self.fingers], 1)
        fn = np.stack([np.asarray(c[f]['fn'], float) for f in self.fingers], 1)
        lost = ~has.all(1) & (self.loss < 0)
        self.loss[lost] = self.tick
        if (self.tick-self.lift_tick0) % self.every:
            return                                          # 30 Hz: the targets hold between tactile reads
        ft = np.stack([np.asarray(c[f]['tangential'], float) for f in self.fingers], 1)
        nrm = np.stack([np.asarray(c[f]['normal'], float) for f in self.fingers], 1)
        force = np.stack([np.asarray(c[f]['force'], float) if 'force' in c[f]
                          else np.asarray(c[f]['normal'], float)*np.asarray(c[f]['fn'], float)[:, None]
                          for f in self.fingers], 1)        # (E, n, 3)
        for e in range(self.E):
            act = np.flatnonzero(has[e] & (fn[e] > FN_MIN))
            if not len(act):
                continue
            mu_hat = float(np.mean(ft[e, act]/fn[e, act]))                      # eq. 6
            G_hat = G/max(G+float(self.a[e]), 1e-3)*force[e, act].sum(0)        # eq. 7
            self.mu_win[e].append(mu_hat)
            self.G_win[e].append(G_hat)
            mu_t = max(max(self.mu_win[e]), 1e-3)                              # max sliding window
            G_t = np.mean(np.stack(self.G_win[e]), 0)                          # mean sliding window
            frames = [tangent_frame(nrm[e, i]) for i in act]
            prev = np.stack([frames[k].T@self.f_prev[e, i] for k, i in enumerate(act)])
            lo = ft[e, act]/mu_t                                               # eq. 5
            try:
                f, res = SOCP.get(len(act)).solve(frames, G_t, prev, mu_t, lo)
            except Exception:                              # noqa: BLE001  (solver failure: keep the targets)
                self.fail[e] += 1
                continue
            self.solves[e] += 1
            self.res_max[e] = max(self.res_max[e], res)
            self.mu_last[e], self.G_last[e] = mu_t, float(np.linalg.norm(G_t))
            self.mu_max[e] = max(self.mu_max[e], mu_t)
            self.G_max[e] = max(self.G_max[e], self.G_last[e])
            for k, i in enumerate(act):
                self.f_prev[e, i] = frames[k]@f[k]
                self.targets[self.fingers[i]][e] = max(float(f[k, 0]), 0.)
                self.lo_max[e, i] = max(self.lo_max[e, i], float(lo[k]))
                self.max_target[e, i] = max(self.max_target[e, i], float(f[k, 0]))

    def aborted_first(self, e) -> bool:
        return False

    def summary(self, e) -> dict:
        rel = (lambda t: int(t-self.lift_tick0) if t >= 0 and self.lift_tick0 >= 0 else None)
        r = lambda x: round(float(x), 4)                                       # noqa: E731
        return dict(mode='tacdexgrasp', solves=int(self.solves[e]), solve_fail=int(self.fail[e]),
                    mu_tilde_final=r(self.mu_last[e]), mu_tilde_max=r(self.mu_max[e]),
                    G_tilde_final_N=r(self.G_last[e]), G_tilde_max_N=r(self.G_max[e]),
                    eq_residual_max_N=r(self.res_max[e]),
                    gamma_low_max={f: r(self.lo_max[e, i]) for i, f in enumerate(self.fingers)},
                    final_forces={f: r(self.targets[f][e]) for f in self.fingers},
                    max_forces={f: r(self.max_target[e, i]) for i, f in enumerate(self.fingers)},
                    loss_tick=rel(self.loss[e]), abort=False)


def patch_scene(sc):
    """Give this scene the force-vector contacts for one episode; returns the undo."""
    import types
    sc._tdg_finger_contacts = sc.finger_contacts
    sc.finger_contacts = types.MethodType(contacts_with_force, sc)

    def undo():
        sc.__dict__.pop('finger_contacts', None)
        sc.__dict__.pop('_tdg_finger_contacts', None)
    return undo
