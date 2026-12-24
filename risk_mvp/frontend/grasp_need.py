"""The fingertip force a grasp needs to carry the object, from geometry and force balance alone (no simulation).

grasp_need(touch, com): the smallest possible value of the LARGEST normal force on one finger with which the contacts
balance gravity, in multiples of the object's weight (1.0: the hardest pressing finger presses with the object's
weight). inf: no force balances it. The largest finger counts because one finger above the damage threshold is
enough to break the object. The weight itself is not needed to compare grasps of the same object.

Model (a linear program):
  - every contact pushes along its inward normal with friction mu (cone approximated by CONE_EDGES edges);
  - a fingertip is a small patch, not a point: it also resists turning about its normal, up to mu x PATCH_M x its
    normal force (bounded separately from the tangential force: slightly optimistic). Without this no two-finger
    grasp could balance a centre of mass beside the line through its two contacts;
  - the centre of mass is the centroid of the measured points' convex hull.
plan_need(obs, plan) takes the contacts from kin.check: first touch, the object does not move. It knows nothing about
the object turning while the fingers close, so a grasp with a low need can still fail: check it in simulation.
"""
from __future__ import annotations

import numpy as np

MU = .6                            # the lowest friction of the layouts (harness.MU)
PATCH_M = .005                     # effective radius of a fingertip patch
CONE_EDGES = 8


def centroid(points) -> np.ndarray:
    """Centroid of the convex hull's volume."""
    from scipy.spatial import ConvexHull
    p = np.asarray(points, float)
    hull = ConvexHull(p)
    inner = p[hull.vertices].mean(0)
    tri = p[hull.simplices]-inner
    vol = np.abs(np.linalg.det(tri))
    return inner+(vol[:, None]*tri.sum(1)/4).sum(0)/vol.sum()


def grasp_need(touch: dict, com, mu: float = MU, patch_m: float = PATCH_M) -> float:
    """touch: {finger: {'point': world position, 'normal_in': normal into the object}} (kin.check's 'touch')."""
    from scipy.optimize import linprog
    fingers = list(touch)
    if len(fingers) < 2:
        return float('inf')
    com, scale = np.asarray(com, float), .01             # scale: torques in cm, only for the solver's conditioning
    F, E = len(fingers), CONE_EDGES
    nv = F*E+2*F+1                                       # cone edges, torsion + and -, the largest normal force
    A_eq, A_ub = np.zeros((6, nv)), np.zeros((2*F, nv))
    for i, f in enumerate(fingers):
        n = np.asarray(touch[f]['normal_in'], float)
        n = n/np.linalg.norm(n)
        arm = np.asarray(touch[f]['point'], float)-com
        t1 = np.cross(n, [0., 0., 1.]) if abs(n[2]) < .9 else np.cross(n, [1., 0., 0.])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        for k, a in enumerate(np.linspace(0, 2*np.pi, E, endpoint=False)):
            d = n+mu*(np.cos(a)*t1+np.sin(a)*t2)         # normal component 1: the variable is a normal force
            A_eq[:, i*E+k] = np.r_[d, np.cross(arm, d)/scale]
        for s, sign in enumerate((1., -1.)):
            A_eq[3:, F*E+2*i+s] = sign*n/scale
        A_ub[i, i*E:(i+1)*E], A_ub[i, -1] = 1., -1.      # this finger's normal force <= the largest
        A_ub[F+i, i*E:(i+1)*E] = -mu*patch_m             # torsion <= mu r x normal force
        A_ub[F+i, F*E+2*i:F*E+2*i+2] = 1.
    cost = np.r_[np.full(F*E, 1e-6), np.zeros(2*F), 1.]
    r = linprog(cost, A_ub=A_ub, b_ub=np.zeros(2*F), A_eq=A_eq, b_eq=[0., 0., 1., 0., 0., 0.],
                bounds=[(0, None)]*nv, method='highs')
    return float(r.x[-1]) if r.status == 0 else float('inf')


def plan_need(obs: dict, plan: dict, check: dict = None, mu: float = MU, patch_m: float = PATCH_M) -> float:
    """grasp_need of a plan's predicted contacts; inf unless kin.check predicts 'ok'. check: its result, if known."""
    from risk_mvp.frontend import kin
    r = check or kin.check(obs, plan)
    if r['predicted'] != 'ok':
        return float('inf')
    com = np.asarray(obs['center'], float)+centroid(obs['points'])
    return grasp_need(r['touch'], com, mu, patch_m)
