"""Hand kinematics and a collision check of a grasp plan against the measured points, without simulating (task
grasp-AA). Pure numpy + trimesh; reads only the robot model (the vendor XHand URDF the simulation loads and its
collision meshes), so a policy may import it and use it at run time, as on the real robot.

Model:
  - forward kinematics of the 12 hand joints from right_hand_link (the wrist frame a plan's offset / quat place:
    harness / episode drive right_hand_link there by IK), from ur7e_xhand_sim/sources/xhand/urdf/xhand_right.urdf;
  - every link's collision mesh as points on its convex hull (Genesis convexifies robot collision meshes), about
    POINT_SPACING_M apart, grouped into the simulation's bodies (a link joined by a fixed joint, e.g. a finger tip,
    belongs to its parent's body, as merge_fixed_links does). Meshes: ur7e_xhand_sim/sources/xhand/meshes (5090), or
    $XHAND_MESH_DIR;
  - the object as the convex hull of the measured points (the simulation uses the object's convex hull too), the
    table as the plane through the lowest measured point.
check(obs, plan) replays the episode's motion in the hand's own geometry:
  descend    the open hand from the pre-grasp point (target + approach) straight to the target
  close      at the target: the non-pressing joints go to their goals (those that wait for the touch stay), the
             pressing fingers' flexion joints close toward their goals at 0.4 rad/s until their distal body touches
and returns what would happen (predicted outcome 'table' / 'pre_touch' / 'never_touched' / 'ok'), gaps, which bodies
touch when, the contact points and normals and simple grasp scores (opposition, distance of the contacts from the
object's centre). It is an approximation: the object does not move, the arm's IK path is taken as a straight line,
links beyond the hand (flange, arm) are not modelled, a finger stops at the first touch. Task AA's step 1 measures
how often it agrees with the simulation (kin.py fk-check, kin.py agree).
quality (task grasp-AC): when every pressing finger touches, check() also returns res['quality']: how well the
predicted fingertip contacts can hold the object (opposition, contact height, lift ratio, Ferrari-Canny epsilon;
see quality()). Task AC's first step measures whether these separate held from dropped grasps (kin.py quality).

  python risk_mvp/frontend/kin.py info                                         # bodies, points, joint limits
  python risk_mvp/frontend/kin.py fk-check --out DIR                           # FK against Genesis (5090)
  python risk_mvp/frontend/kin.py agree --run DIR --obs PKL --out DIR          # predicted vs simulated outcomes
  python risk_mvp/frontend/kin.py quality --run DIR --obs PKL --out DIR        # quality vs held / dropped
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.grasp import library as L  # noqa: E402

URDF = ROOT/'ur7e_xhand_sim/sources/xhand/urdf/xhand_right.urdf'
MESH_DIR = ROOT/'ur7e_xhand_sim/sources/xhand/meshes'
ROOT_LINK = 'right_hand_link'
URDF_JOINTS = ('right_hand_thumb_bend_joint', 'right_hand_thumb_rota_joint1', 'right_hand_thumb_rota_joint2',
               'right_hand_index_bend_joint', 'right_hand_index_joint1', 'right_hand_index_joint2',
               'right_hand_mid_joint1', 'right_hand_mid_joint2', 'right_hand_ring_joint1', 'right_hand_ring_joint2',
               'right_hand_pinky_joint1', 'right_hand_pinky_joint2')              # library.HAND_JOINTS order
DISTAL = dict(thumb='right_hand_thumb_rota_link2', index='right_hand_index_rota_link2', middle='right_hand_mid_link2')
POINT_SPACING_M = .004
TOUCH_TOL_M = .002                # a body within this of the object's hull touches it
TABLE_TOL_M = .001                # a point this far below the table plane touches the table
DESCEND_SAMPLES = 16
CLOSE_SPEED_RAD_S, AUX_MIN_RAD, CONTROL_HZ = .4, .05, 60       # episode.py
CLOSE_TICKS = 120                 # episode.PHASE_TICKS['close'] (plus the extra time a wider hand gets)
TICK_STRIDE = 2                   # close sweep evaluated every this many control ticks
FLEX = {'thumb_rota1', 'thumb_rota2', 'index1', 'index2', 'mid1', 'mid2', 'ring1', 'ring2', 'pinky1', 'pinky2'}


# ---------------------------------------------------------------- geometry helpers
def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def axis_angle(axis, a):
    k = np.asarray(axis, float)/np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K


def quat_mat(q):
    w, x, y, z = np.asarray(q, float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def tf(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


# ---------------------------------------------------------------- robot model
class HandModel:
    """Kinematic tree of the hand below ROOT_LINK and the collision points of its bodies."""

    def __init__(self, urdf: Path = URDF, mesh_dir: Optional[Path] = None, link_points: Optional[dict] = None,
                 spacing: float = POINT_SPACING_M):
        root = ET.parse(urdf).getroot()
        self.joints = {}                       # child link -> joint info
        for j in root.findall('joint'):
            o = j.find('origin')
            xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
            rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
            ax = j.find('axis')
            self.joints[j.find('child').get('link')] = dict(
                name=j.get('name'), type=j.get('type'), parent=j.find('parent').get('link'),
                T=tf(rpy_mat(*rpy), xyz), axis=np.array([float(v) for v in ax.get('xyz').split()]) if ax is not None
                else np.zeros(3))
        self.links = [ROOT_LINK]+self._below(ROOT_LINK)
        self.qidx = {n: i for i, n in enumerate(URDF_JOINTS)}
        self.body = {l: self._body(l) for l in self.links}
        self.bodies = sorted(set(self.body.values()), key=self.links.index)
        self.collision = {}
        for link in root.findall('link'):
            c = link.find('collision')
            if c is None or link.get('name') not in self.body:
                continue
            o = c.find('origin')
            xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
            rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
            m = c.find('geometry/mesh')
            if m is not None:
                self.collision[link.get('name')] = (Path(m.get('filename')).name, tf(rpy_mat(*rpy), xyz))
        self._points = link_points
        self.mesh_dir = Path(mesh_dir or os.environ.get('XHAND_MESH_DIR', MESH_DIR))
        self.spacing = spacing

    def _below(self, link):
        out = []
        for child, j in self.joints.items():
            if j['parent'] == link:
                out += [child]+self._below(child)
        return out

    def _body(self, link):
        while link != ROOT_LINK and self.joints[link]['type'] == 'fixed':
            link = self.joints[link]['parent']
        return link

    def fk(self, q) -> Dict[str, np.ndarray]:
        """Link frames (4x4) in ROOT_LINK's frame for the 12 hand joints q (rad, library.HAND_JOINTS order)."""
        q = np.asarray(q, float).reshape(12)
        T = {ROOT_LINK: np.eye(4)}
        for link in self.links[1:]:
            j = self.joints[link]
            M = T[j['parent']]@j['T']
            if j['type'] in ('revolute', 'continuous'):
                M = M@tf(axis_angle(j['axis'], q[self.qidx[j['name']]]), np.zeros(3))
            T[link] = M
        return T

    def link_points(self) -> Dict[str, np.ndarray]:
        """Points on each link's convex collision hull, in the link's frame (loaded once)."""
        if self._points is None:
            self._points = _sample_links(self.mesh_dir, tuple(sorted(self.collision.items(), key=lambda kv: kv[0])),
                                         self.spacing)
        return self._points

    def body_points(self, q) -> Dict[str, np.ndarray]:
        """Collision points of every body in ROOT_LINK's frame, (n, 3) each."""
        T, P, out = self.fk(q), self.link_points(), {}
        for link, pts in P.items():
            w = pts@T[link][:3, :3].T+T[link][:3, 3]
            out.setdefault(self.body[link], []).append(w)
        return {b: np.concatenate(v) for b, v in out.items()}


def _sample_links(mesh_dir: Path, collision: tuple, spacing: float) -> Dict[str, np.ndarray]:
    import trimesh
    out = {}
    for link, (fname, T) in collision:
        path = mesh_dir/fname
        if not path.is_file():
            raise FileNotFoundError(f'{path}: the hand collision meshes are on the 5090 '
                                    f'(ur7e_xhand_sim/sources/xhand/meshes) or in $XHAND_MESH_DIR')
        hull = trimesh.load(str(path), force='mesh').convex_hull
        n = int(np.clip(hull.area/spacing**2, 20, 4000))
        pts = np.concatenate([hull.vertices, trimesh.sample.sample_surface(hull, n, seed=0)[0]])
        key = np.floor(pts/spacing).astype(np.int64)
        _, keep = np.unique(key, axis=0, return_index=True)
        pts = pts[np.sort(keep)]
        out[link] = pts@T[:3, :3].T+T[:3, 3]
    return out


@lru_cache(maxsize=1)
def model() -> HandModel:
    return HandModel()


# ---------------------------------------------------------------- object
class ObjectHull:
    """Convex hull of the measured points (world frame): signed distance (max over faces, <= 0 inside) and the
    outward normal of the nearest face."""

    def __init__(self, obs: dict, table_z: Optional[float] = None):
        from scipy.spatial import ConvexHull
        pts = np.asarray(obs['center'], float)+np.asarray(obs['points'], float)
        h = ConvexHull(pts)
        self.A, self.b = h.equations[:, :3], h.equations[:, 3]
        self.center = pts[h.vertices].mean(0)
        self.points = pts[h.vertices]
        self.top_z = float(pts[:, 2].max())
        self.table_z = float(pts[:, 2].min()) if table_z is None else float(table_z)

    def sdf(self, x):
        return (np.asarray(x)@self.A.T+self.b).max(1)

    def normal(self, x):
        return self.A[int(np.argmax(self.A@np.asarray(x)+self.b))]


# ---------------------------------------------------------------- the check
def hand_fields(plan: dict):
    """(open (12,), close goals (12,), press) of a plan: its free hand or the template's (with its aperture)."""
    fs = plan['finger_set']
    press = tuple(plan.get('press') or L.FINGER_SETS[fs]['fingers'])
    o = plan.get('hand_open')
    o = L.open_posture(fs, float(plan.get('aperture', 0.) or 0.)) if o is None else np.asarray(o, float)
    c = plan.get('hand_close')
    c = L.close_goals(fs, press) if c is None else np.asarray(c, float)
    return np.clip(o, L.HAND_LOWER, L.HAND_UPPER), np.clip(c, L.HAND_LOWER, L.HAND_UPPER), press


def close_ticks(fs: str, hand_open) -> int:
    """episode.PHASE_TICKS['close'] + episode.extra_close_ticks for this open hand."""
    deficit = float(np.max(np.asarray(L.template(fs)['open_hand_rad'], float)-np.asarray(hand_open), initial=0.))
    return CLOSE_TICKS+(int(np.ceil(deficit/CLOSE_SPEED_RAD_S*CONTROL_HZ-1e-9)) if deficit > 1e-9 else 0)


def check(obs: dict, plan: dict, hand: Optional[HandModel] = None, table_z: Optional[float] = None,
          *, return_contact_pose=False) -> dict:
    """What the plan would do, from the hand's geometry and the measured points alone (see the module docstring).
    plan: as a policy returns it (raw fields are fine: offset, quat, approach, finger_set, aperture, hand_open,
    hand_close, press)."""
    hand = hand or model()
    obj = ObjectHull(obs, table_z)
    fs = plan['finger_set']
    q_open, q_close, press = hand_fields(plan)
    R = quat_mat(plan['quat'])
    target = np.asarray(obs['center'], float)+np.asarray(plan['offset'], float)
    approach = np.asarray(plan.get('approach', (0., 0., .12)), float)

    def world(pts, pos):
        return pts@R.T+pos

    # descend: open hand, pre-grasp point -> target
    B_open = hand.body_points(q_open)
    gap_obj, gap_tab, path_touch = np.inf, np.inf, set()
    at_target = {}
    for s in np.linspace(0., 1., DESCEND_SAMPLES):
        pos = target+(1-s)*approach
        for b, pts in B_open.items():
            w = world(pts, pos)
            d = float(obj.sdf(w).min())
            t = float(w[:, 2].min()-obj.table_z)
            gap_obj, gap_tab = min(gap_obj, d), min(gap_tab, t)
            if d <= TOUCH_TOL_M:
                path_touch.add(b)
            if s == 1.:
                at_target[b] = (d, t)
    pre_touch = sorted(b for b, (d, _) in at_target.items() if d <= TOUCH_TOL_M)
    table = gap_tab < -TABLE_TOL_M

    # close at the target
    q = q_open.copy()
    pcols = {f: list(L.FINGER_HAND_COLS[f]) for f in press}
    driven = sorted(c for f in press for c in pcols[f])
    others = [k for k in range(12) if k not in driven]
    aux = [k for k in others if L.HAND_JOINTS[k] in FLEX and q_close[k]-q_open[k] > AUX_MIN_RAD]
    now = [k for k in others if k not in aux]
    q[now] = q_close[now]
    touch, other_first, table_close = {}, {}, False
    step = CLOSE_SPEED_RAD_S/CONTROL_HZ*TICK_STRIDE
    n_ticks = close_ticks(fs, q_open)
    for tick in range(0, n_ticks+1, TICK_STRIDE):
        if tick:
            for f in press:
                if f not in touch:
                    q[pcols[f]] += np.clip(q_close[pcols[f]]-q[pcols[f]], -step, step)
        B = hand.body_points(q)
        for b, pts in B.items():
            w = world(pts, target)
            d = obj.sdf(w)
            if w[:, 2].min() < obj.table_z-TABLE_TOL_M:
                table_close = True
            f = next((f for f in press if DISTAL[f] == b), None)
            if d.min() <= TOUCH_TOL_M:
                if f is not None and f not in touch:
                    p = w[d <= TOUCH_TOL_M].mean(0)
                    touch[f] = dict(tick=tick, point=p.round(4).tolist(), normal_in=(-obj.normal(p)).round(3).tolist())
                elif f is None and b not in other_first and len(touch) < len(press):
                    other_first[b] = tick
        if len(touch) == len(press):
            break

    never = [f for f in press if f not in touch]
    res = dict(predicted='table' if table else 'pre_touch' if pre_touch else 'never_touched' if never else 'ok',
               pre_touch_bodies=pre_touch, descend_touch_bodies=sorted(path_touch), gap_object_m=round(gap_obj, 4),
               gap_table_m=round(gap_tab, 4), touch=touch, never_touched=never,
               other_bodies_first={b: t for b, t in other_first.items()}, table_while_closing=table_close)
    if return_contact_pose:
        # Each pressing finger stopped at its first predicted distal contact.
        res['contact_pose'] = q.copy() if not never else None
    if len(touch) >= 2 and 'thumb' in touch:
        nt = np.array(touch['thumb']['normal_in'])
        no = [np.array(touch[f]['normal_in']) for f in touch if f != 'thumb']
        res['opposition'] = round(float(np.mean([-nt@n for n in no])), 3)
        cpt = np.mean([touch[f]['point'] for f in touch], 0)
        res['contact_offset_m'] = round(float(np.linalg.norm((cpt-obj.center)[:2])), 4)
        res['contact_height_m'] = round(float(cpt[2]-obj.table_z), 4)
        if not never:
            res['quality'] = quality(touch, obj)
    return res


# ---------------------------------------------------------------- grasp quality (task grasp-AC)
MU_QUALITY = .5                   # friction the quality assumes (the allocator's lower bound)
CONE_EDGES = 8


def quality(touch: dict, obj: 'ObjectHull', mu: float = MU_QUALITY) -> dict:
    """How well the predicted fingertip contacts hold the object, from geometry alone (point contacts with friction
    mu, unit-strength friction cones approximated by CONE_EDGES edges; torques about the hull's centre, divided by
    the hull's radius so forces and torques are comparable):
      opposition    mean -cos(thumb normal, other normal): 1 = exactly opposed
      height_frac   contact centroid height above the table / object height (0 table, 1 top)
      height_gap    |thumb height - mean height of the others| / object height
      lift_ratio    the largest upward force through the centre (no net torque) per unit of total normal force,
                    divided by mu: 1 = as good as a horizontal antipodal pinch; 0 = cannot lift without turning it
      eps           Ferrari-Canny epsilon of the contact wrenches (radius of the largest wrench ball the grasp
                    resists with unit total normal force); <= 0: not force closure
    Needs at least two contacts including the thumb; None otherwise."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    if 'thumb' not in touch or len(touch) < 2:
        return None
    P = {f: np.asarray(v['point'], float) for f, v in touch.items()}
    N = {f: np.asarray(v['normal_in'], float)/np.linalg.norm(v['normal_in']) for f, v in touch.items()}
    c = obj.center
    top = float(obj.top_z)
    h = max(top-obj.table_z, 1e-3)
    radius = max(float(np.linalg.norm(obj.points-c, axis=1).max()), 1e-3)
    W = []
    for f in touch:
        n = N[f]
        t1 = np.cross(n, [0., 0., 1.]) if abs(n[2]) < .9 else np.cross(n, [1., 0., 0.])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        for a in np.linspace(0, 2*np.pi, CONE_EDGES, endpoint=False):
            d = n+mu*(np.cos(a)*t1+np.sin(a)*t2)
            W.append(np.concatenate([d, np.cross(P[f]-c, d)/radius]))
    W = np.array(W)
    others = [f for f in touch if f != 'thumb']
    res = dict(opposition=round(float(np.mean([-N['thumb']@N[f] for f in others])), 3),
               height_frac=round(float((np.mean([P[f][2] for f in touch])-obj.table_z)/h), 3),
               height_gap=round(float(abs(P['thumb'][2]-np.mean([P[f][2] for f in others]))/h), 3))
    # lift: max s with sum_k lam_k W_k = s * (0,0,1, 0,0,0), lam >= 0, sum lam <= 1 (lam = normal force per edge)
    K = len(W)
    A_eq = np.zeros((6, K+1))
    A_eq[:, :K] = W.T
    A_eq[2, K] = -1.
    r = linprog(np.r_[np.zeros(K), -1.], A_ub=np.r_[np.ones(K), 0.][None], b_ub=[1.], A_eq=A_eq, b_eq=np.zeros(6),
                bounds=[(0, None)]*(K+1), method='highs')
    res['lift_ratio'] = round(float(-r.fun/mu), 3) if r.status == 0 else 0.
    try:
        hull = ConvexHull(W, qhull_options='QJ')
        res['eps'] = round(float((-hull.equations[:, -1]).min()), 4)
    except Exception:                                          # noqa: BLE001  (degenerate: fewer than 7 points span)
        res['eps'] = 0.
    return res


# ---------------------------------------------------------------- 5090 checks
def cmd_info(a):
    m = model()
    print('bodies:', len(m.bodies))
    try:
        B = m.body_points(np.zeros(12))
        for b in m.bodies:
            print(f'  {b:36s} {len(B.get(b, [])):5d} points')
    except FileNotFoundError as e:
        print('  (no meshes here)', e)
    for n, lo, hi in zip(L.HAND_JOINTS, L.HAND_LOWER, L.HAND_UPPER):
        print(f'  {n:12s} [{lo:+.3f}, {hi:+.3f}] rad')


def cmd_fk_check(a):
    """Link frames of the simulation's robot (Genesis) against HandModel.fk, random hand postures."""
    from risk_mvp.scene import GraspScene, cpu, quat_to_mat
    rng = np.random.default_rng(0)
    E = a.envs
    sc = GraspScene('012_strawberry', E, backend=a.backend)
    m = model()
    q = rng.uniform(L.HAND_LOWER, L.HAND_UPPER, (E, 12))
    full = np.tile(sc.home, (E, 1))
    full[:, 6:] = q
    sc.robot.set_dofs_position(full, sc.idx, zero_velocity=True)
    wp, wq = cpu(sc.wrist.get_pos()).reshape(E, 3), cpu(sc.wrist.get_quat()).reshape(E, 4)
    Rw = quat_to_mat(wq)
    rows, worst = [], 0.
    for b in m.bodies[1:]:
        try:
            link = sc.robot.get_link(b)
        except Exception:                                      # noqa: BLE001
            rows.append(dict(body=b, missing=True))
            continue
        p, qq = cpu(link.get_pos()).reshape(E, 3), cpu(link.get_quat()).reshape(E, 4)
        err_p, err_r = [], []
        for e in range(E):
            T = m.fk(q[e])[b]
            rel_p = Rw[e].T@(p[e]-wp[e])
            rel_R = Rw[e].T@quat_to_mat(qq[e])
            err_p.append(np.linalg.norm(rel_p-T[:3, 3])*1000)
            err_r.append(np.degrees(np.arccos(np.clip((np.trace(rel_R.T@T[:3, :3])-1)/2, -1, 1))))
        rows.append(dict(body=b, pos_err_mm_max=round(float(max(err_p)), 3), rot_err_deg_max=round(float(max(err_r)), 3)))
        worst = max(worst, max(err_p))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(envs=E, worst_pos_err_mm=round(worst, 3), bodies=rows)
    (out/'fk_check.json').write_text(json.dumps(res, indent=1)+'\n')
    for r in rows:
        print(r)
    print(f'worst position error {worst:.3f} mm ->', 'OK' if worst < 1. else 'MISMATCH')


def agreement(records, obs_by_object, hand=None) -> dict:
    """Predicted (check) vs simulated outcome of every first attempt of a run."""
    sim_kinds = ('table', 'pre_touch', 'never_touched')
    conf, per_obj = {}, {}
    for r in records:
        a = r['attempts'][0] if r['attempts'] else None
        if not a or 'plan' not in a:
            continue
        sim = a['outcome'] if a['outcome'] in sim_kinds else 'ok'
        pred = check(obs_by_object[r['object']][r['layout']], a['plan'], hand)['predicted']
        conf.setdefault(sim, {}).setdefault(pred, 0)
        conf[sim][pred] += 1
        o = per_obj.setdefault(r['object'], dict(n=0, agree=0, sim_pre_touch=0, pred_pre_touch=0))
        o['n'] += 1
        o['agree'] += int(pred == sim)
        o['sim_pre_touch'] += int(sim == 'pre_touch')
        o['pred_pre_touch'] += int(pred == 'pre_touch')
    n = sum(sum(v.values()) for v in conf.values())
    agree = sum(conf.get(k, {}).get(k, 0) for k in (*sim_kinds, 'ok'))
    pt = conf.get('pre_touch', {})
    pred_pt = sum(v.get('pre_touch', 0) for v in conf.values())
    return dict(n=n, agree=round(agree/max(n, 1), 3),
                pre_touch_recall=round(pt.get('pre_touch', 0)/max(sum(pt.values()), 1), 3),
                pre_touch_precision=round(pt.get('pre_touch', 0)/max(pred_pt, 1), 3),
                confusion_sim_to_pred=conf, per_object=per_obj)


def cmd_agree(a):
    import pickle
    res = json.loads((Path(a.run)/'results.json').read_text())
    with open(a.obs, 'rb') as f:
        ob = pickle.load(f)
    assert ob['seed'] == res['seed'] and ob['layouts_per_object'] >= res['layouts_per_object'], \
        f"observations (seed {ob['seed']}) do not match the run (seed {res['seed']})"
    import time
    t0 = time.time()
    g = agreement(res['records'], ob['obs'])
    g['ms_per_check'] = round((time.time()-t0)*1000/max(g['n'], 1), 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'agree.json').write_text(json.dumps(g, indent=1)+'\n')
    lines = [f"# kin.check vs simulation ({a.run}, first attempts: {g['n']})", '',
             f"agree {g['agree']:.0%}; pre_touch recall {g['pre_touch_recall']:.0%}, precision "
             f"{g['pre_touch_precision']:.0%}; {g['ms_per_check']} ms per check", '', '| simulated \\ predicted | ' +
             ' | '.join(('table', 'pre_touch', 'never_touched', 'ok'))+' |', '|---|---|---|---|---|']
    for s in ('table', 'pre_touch', 'never_touched', 'ok'):
        lines.append(f'| {s} | '+' | '.join(str(g['confusion_sim_to_pred'].get(s, {}).get(p, 0))
                                           for p in ('table', 'pre_touch', 'never_touched', 'ok'))+' |')
    lines += ['', '| object | n | agree | simulated pre_touch | predicted pre_touch |', '|---|---|---|---|---|']
    for o, v in g['per_object'].items():
        lines.append(f"| {o} | {v['n']} | {v['agree']} | {v['sim_pre_touch']} | {v['pred_pre_touch']} |")
    (out/'agree.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


QUALITY_KEYS = ('opposition', 'height_frac', 'height_gap', 'lift_ratio', 'eps')
HELD, DROPPED = ('held',), ('lost_lift', 'lost_hold', 'no_lift', 'lost_close')


def auc(pos, neg) -> Optional[float]:
    """P(a held grasp scores higher than a dropped one), ties half."""
    if not len(pos) or not len(neg):
        return None
    p, n = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None]
    return float(((p > n).sum()+.5*(p == n).sum())/(p.size*n.size))


def quality_table(records, obs_by_object, hand=None) -> dict:
    """Quality of every first attempt that kin predicts 'ok' and the simulation ended held or dropped
    (lost_close / lost_lift / lost_hold / no_lift), against that outcome."""
    rows = []
    for r in records:
        a = r['attempts'][0] if r['attempts'] else None
        if not a or 'plan' not in a or a['outcome'] not in HELD+DROPPED:
            continue
        c = check(obs_by_object[r['object']][r['layout']], a['plan'], hand)
        if c['predicted'] != 'ok' or not c.get('quality'):
            continue
        rows.append(dict(object=r['object'], layout=r['layout'], outcome=a['outcome'],
                         held=a['outcome'] in HELD, **c['quality']))
    summ = {}
    objs = sorted({x['object'] for x in rows})
    for k in QUALITY_KEYS:
        pos = [x[k] for x in rows if x['held']]
        neg = [x[k] for x in rows if not x['held']]
        within = []
        for o in objs:
            po = [x[k] for x in rows if x['object'] == o and x['held']]
            ne = [x[k] for x in rows if x['object'] == o and not x['held']]
            if len(po) >= 3 and len(ne) >= 3:
                within.append((auc(po, ne), len(po)+len(ne)))
        v = np.array([x[k] for x in rows])
        terc = []
        if len(v) >= 9:
            q1, q2 = np.quantile(v, [1/3, 2/3])
            for lo, hi in ((-np.inf, q1), (q1, q2), (q2, np.inf)):
                sel = [x['held'] for x in rows if lo < x[k] <= hi]
                terc.append(dict(range=[None if np.isinf(lo) else round(float(lo), 3),
                                        None if np.isinf(hi) else round(float(hi), 3)],
                                 n=len(sel), held=round(float(np.mean(sel)), 3) if sel else None))
        summ[k] = dict(auc_pooled=None if auc(pos, neg) is None else round(auc(pos, neg), 3),
                       auc_within_objects=round(float(np.average([w for w, _ in within], weights=[n for _, n in within])), 3)
                       if within else None, objects_within=len(within), tertiles=terc)
    return dict(n=len(rows), held=sum(x['held'] for x in rows), summary=summ, rows=rows)


def cmd_quality(a):
    import pickle
    res = json.loads((Path(a.run)/'results.json').read_text())
    with open(a.obs, 'rb') as f:
        ob = pickle.load(f)
    assert ob['seed'] == res['seed'] and ob['layouts_per_object'] >= res['layouts_per_object'], \
        f"observations (seed {ob['seed']}) do not match the run (seed {res['seed']})"
    g = quality_table(res['records'], ob['obs'])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'quality.json').write_text(json.dumps(g, indent=1)+'\n')
    lines = [f"# kin.quality vs simulation ({a.run}, first attempts predicted ok that ended held or dropped: "
             f"{g['n']}, held {g['held']})", '',
             'AUC: probability that a held grasp scores higher than a dropped one (0.5 = no information; '
             'below 0.5 = lower is better). Within objects: the same, only comparing grasps of the same object '
             '(objects with at least 3 held and 3 dropped), weighted by count.', '',
             '| score | AUC pooled | AUC within objects (objects) | held rate by tertile (low / mid / high) |',
             '|---|---|---|---|']
    for k, v in g['summary'].items():
        t = ' / '.join('–' if x['held'] is None else f"{x['held']:.0%} (n={x['n']})" for x in v['tertiles'])
        lines.append(f"| {k} | {v['auc_pooled']} | {v['auc_within_objects']} ({v['objects_within']}) | {t} |")
    (out/'quality.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('info')
    f = sub.add_parser('fk-check')
    f.add_argument('--out', required=True)
    f.add_argument('--envs', type=int, default=16)
    f.add_argument('--backend', default='gpu')
    g = sub.add_parser('agree')
    g.add_argument('--run', required=True, help='an eval_stages run directory (results.json)')
    g.add_argument('--obs', required=True, help='eval_stages obs pickle with the same seed')
    g.add_argument('--out', required=True)
    q = sub.add_parser('quality', help='does kin.quality separate held from dropped grasps? (task grasp-AC)')
    q.add_argument('--run', required=True, help='an eval_stages run directory (results.json)')
    q.add_argument('--obs', required=True, help='eval_stages obs pickle with the same seed')
    q.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    dict(info=cmd_info, quality=cmd_quality, **{'fk-check': cmd_fk_check, 'agree': cmd_agree})[a.cmd](a)


if __name__ == '__main__':
    main()
