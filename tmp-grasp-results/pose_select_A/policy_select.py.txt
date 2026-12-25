"""仅根据带噪点云选择抓姿，并对未移动的失败重试。"""
import numpy as np
from risk_mvp.frontend.api import library_pose, hand_template, HAND_LOWER
from risk_mvp.frontend import kin

def geometry(obs):
    points = np.asarray(obs['points'], float)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    angles = np.linspace(0, np.pi, 90, endpoint=False)
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    widths = np.ptp(points[:, :2] @ axes.T, axis=0)
    xy = points[points[:, 2] > points[:, 2].max() - 0.01, :2]
    if len(xy) >= 12:
        mask = np.ones(len(xy), dtype=bool)
        for _ in range(5):
            v = xy[mask]
            fit = np.linalg.lstsq(np.c_[2 * v, np.ones(len(v))], np.sum(v * v, axis=1), rcond=None)[0]
            radii = np.linalg.norm(xy - fit[:2], axis=1)
            residual = np.abs(radii - np.median(radii))
            mask = residual <= max(0.002, np.quantile(residual, 0.8))
        if np.median(residual) < 0.002 and abs(np.median(radii) - widths.min() / 2) < 0.15 * widths.min():
            center[:2] = fit[:2]
    yaw = 0.0
    elongated = widths.max() > 1.15 * widths.min()
    if elongated:
        yaw = float(np.rad2deg(angles[np.argmin(widths)]))
        side = np.array([-np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))])
        support = (points[:, :2] - center[:2]) @ side
        if support.max() + support.min() > 0:
            yaw += 180.0
    return (points, center, widths, yaw, elongated)

def placement(obs):
    points, center, widths, yaw, elongated = geometry(obs)
    if obs['height'] / widths.min() < 0.8:
        p = library_pose(dict(obs, points=points - center), 'wrap', yaw, -45, 'M')
        a = np.deg2rad(yaw)
        p['offset'] = p['offset'] + center - 0.015 * np.array([np.cos(a), np.sin(a), 0.0])
        return p
    fs = 'wrap' if elongated else 'tripod'
    p = library_pose(dict(obs, points=points - center), fs, yaw, -30 if elongated else 0, 'M')
    shift = -0.005 * np.clip((obs['height'] - 0.055) / 0.025, 0.0, 1.0)
    a = np.deg2rad(yaw)
    p['offset'] = p['offset'] + center + shift * np.array([np.cos(a), np.sin(a), 1.0])
    if obs['height'] / widths.min() > 1.4:
        p['offset'][2] += 0.025
        inward = np.clip(widths.min() - 0.05, 0.0, 0.04)
        p['offset'] -= inward * np.array([np.cos(a), np.sin(a), 0.0])
    return p

def grasp_score(r):
    ticks = [v['tick'] for v in r['touch'].values()]
    spread = max(ticks, default=120) - min(ticks, default=0)
    return 100 * (r['predicted'] == 'ok') + 10 * r.get('opposition', -1) - 100 * r.get('contact_offset_m', 0.1) - 0.02 * spread - 20 * r['table_while_closing'] + 200 * min(r['gap_table_m'], 0.015)

def low_plan(obs):
    points, center, widths, yaw, _ = geometry(obs)
    yaw = float(np.argmin(widths) * 2.0)
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.0])
    thin = obs['height'] / widths.min() < 0.4
    side = np.array([-axis[1], axis[0], 0.0])
    center[:2] = 0.5 * ((points @ axis).min() + (points @ axis).max()) * axis[:2] + 0.5 * ((points @ side).min() + (points @ side).max()) * side[:2]
    distance = np.abs((points - center) @ side)
    local = points[distance <= np.quantile(distance, 0.35)]
    projection = (local - center) @ axis
    bend = 0.5 * (projection.min() + projection.max())
    if bend < 0.0:
        yaw += 180.0
        axis = -axis
    candidates = []
    for tilt in (-45, -30, -15, 0):
        for opposition in (1.1,):
            inward = 0.025
            p = library_pose(dict(obs, points=points - center), 'pinch', yaw, tilt, 'M')
            p['offset'] += center - inward * axis
            h = hand_template('pinch')
            h['hand_open'][0] = opposition
            h['hand_close'][0] = opposition
            h['hand_open'][6:] = 0.0
            h['hand_close'][6:] = 0.0
            p.update(h)
            r = kin.check(obs, p)
            dz = max(0.0, 0.008 - r['gap_table_m'])
            if dz > 0.0:
                p['offset'][2] += dz
                r = kin.check(obs, p)
            candidates.append((grasp_score(r), p))
    return max(candidates, key=lambda x: x[0])[1]

def thin_plan(obs, x):
    yaw, tilt, dx, dy, dz, opp, thumb, index = x
    pts = np.asarray(obs['points'])
    X, Y, Z = (pts - pts.mean(0)).T
    a, b, c = np.linalg.lstsq(np.c_[X * X, 2 * X * Y, Y * Y, X, Y, np.ones(len(X))], Z, rcond=None)[0][:3]
    vec = np.linalg.eigh([[a, b], [b, c]])[1][:, 1]
    yaw += (np.degrees(np.arctan2(vec[1], vec[0])) + 90) % 180 - 90
    angle = np.deg2rad(yaw)
    u = np.array([np.cos(angle), np.sin(angle), 0.0])
    v = np.array([-u[1], u[0], 0.0])
    basis = np.stack([u, v, [0.0, 0.0, 1.0]])
    center = np.quantile(pts @ basis.T, [0.05, 0.95], axis=0).mean(0) @ basis
    p = library_pose(dict(obs, points=pts - center), 'pinch', yaw, tilt, 'M')
    p['offset'] += center + np.array([dx, dy, dz]) @ basis * 0.001
    h = hand_template('pinch')
    for key in ('hand_open', 'hand_close'):
        h[key][0] = opp
        h[key][6:] = 0.0
    h['hand_open'][1:3] += thumb
    h['hand_open'][4:6] += index
    p.update(h)
    return p
PARAMS = [2.724970558344191, -47.28533453190369, -1.8233685313123917, -0.14748910094201984, -5.992496807351446, 1.1024630276183156, 0.0, 0.0]

def original_plan(obs):
    _, _, widths, _, _ = geometry(obs)
    p = low_plan(obs) if obs['height'] / widths.min() < 0.6 else placement(obs)
    if obs['height'] / widths.min() > 1.4:
        candidates = [(grasp_score(kin.check(obs, p)) + 1.0, p)]
        for dz in (0.025, 0.05):
            q = dict(p, offset=p['offset'] + np.array([0.0, 0.0, dz]))
            candidates.append((grasp_score(kin.check(obs, q)) - 10 * dz, q))
        p = max(candidates, key=lambda x: x[0])[1]
    r = kin.check(obs, p)
    if r['predicted'] == 'ok':
        touch = r['touch']
        lag = touch['thumb']['tick'] - np.mean([v['tick'] for f, v in touch.items() if f != 'thumb'])
        span = np.ptp([v['point'][2] for v in touch.values()])
        if lag > 0 and span < 0.5 * widths.min():
            h = hand_template(p['finger_set'], p.get('aperture', 0.0))
            h['hand_open'] = np.array(p.get('hand_open', h['hand_open']), copy=True)
            h['hand_close'] = np.array(p.get('hand_close', h['hand_close']), copy=True)
            h['hand_open'][1:3] += min(0.2, lag * 0.4 / 60)
            q = dict(p, **h)
            q.pop('aperture', None)
            if kin.check(obs, q)['predicted'] == 'ok':
                return q
    return p

def narrow_plan(obs, gap=0.001):
    pts, c, w, yaw, elongated = geometry(obs)
    p = library_pose(dict(obs, points=pts - c), 'pinch', yaw, -45, 'M')
    p['offset'] += c
    h = hand_template('pinch')
    h['hand_open'][0] = h['hand_close'][0] = 1.1
    h['hand_open'][6:] = 0.0
    h['hand_close'][6:] = 0.0
    p.update(h)
    r = kin.check(obs, p)
    p['offset'][2] += gap - r['gap_table_m']
    r = kin.check(obs, p)
    latest = max([v['tick'] for v in r['touch'].values()], default=0)
    for finger, cols in [('thumb', [1, 2]), ('index', [4, 5])]:
        lag = max(0, latest - r['touch'].get(finger, {'tick': latest})['tick']) * 0.4 / 60.0
        amount = min(0.3, lag, float(np.min(p['hand_open'][cols] - np.asarray(HAND_LOWER)[cols])))
        p['hand_open'][cols] -= amount
    r = kin.check(obs, p)
    p['offset'][2] += gap - r['gap_table_m']
    return p

def baseline_plan(obs):
    pts, c, w, yaw, elongated = geometry(obs)
    ratio = obs['height'] / w.min()
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.0])
    if obs['height'] < 0.035 and ratio < 0.8 and (w.max() < 0.1):
        x = list(PARAMS)
        x[1] = -60.0
        return thin_plan(obs, x)
    if w.min() < 0.045:
        return narrow_plan(obs)
    if w.min() > 0.08 and ratio > 0.8:
        p = library_pose(dict(obs, points=pts - c), 'tripod', yaw, -45, 'M')
        p['offset'] += c - 0.04 * axis + np.array([0.0, 0.0, -0.01])
        p['aperture'] = 0.5
        r = kin.check(obs, p)
        p['offset'][2] += max(0.0, 0.008 - r['gap_table_m'])
        return p
    if 0.5 < ratio < 0.85 and w.max() / w.min() < 1.8:
        scale = np.clip((w.min() - 0.05) / 0.02, 0.0, 1.0)
        p = library_pose(dict(obs, points=pts - c), 'wrap', yaw, -30, 'M')
        p['offset'] += c + (-0.015 - 0.01 * scale) * axis + np.array([0.0, 0.0, -0.01 * scale * np.clip((ratio - 0.5) / 0.2, 0.0, 1.0)])
        r = kin.check(obs, p)
        p['offset'][2] += max(0.0, 0.008 - r['gap_table_m'])
        return p
    p = original_plan(obs)
    if ratio > 2.0:
        cs = []
        for dz in (0.0, -0.04):
            q = dict(p, offset=p['offset'] + np.array([0.0, 0.0, dz]))
            r = kin.check(obs, q)
            score = grasp_score(r) - 100 * (r['predicted'] == 'ok') - 10000 * max(0.0, -r['gap_object_m'] - 0.006) - 100 * len(r['never_touched']) - 200 * (r['predicted'] == 'table') - 100 * dz
            cs.append((score, q))
        p = max(cs, key=lambda v: v[0])[1]
    return p

def baseline_retry(obs, report):
    if report['outcome'] == 'table':
        return narrow_plan(obs, gap=0.001 + 0.003 * (obs['attempt'] - 1))
    return None


# 候选始终以原有抓姿开头；其余改变接触高度、夹持方向和施力手指。
def pose_options(obs):
    from copy import deepcopy
    from risk_mvp.frontend.api import quat_mul
    _, center, _, _, _ = geometry(obs)
    base = baseline_plan(obs)
    plans = [base]
    q = deepcopy(base)
    q['offset'][2] -= 0.006
    plans.append(q)
    q = deepcopy(base)
    q['offset'][:2] = 2*center[:2]-q['offset'][:2]
    q['quat'] = quat_mul(np.array([0., 0., 0., 1.]), q['quat'])
    plans.append(q)
    q = deepcopy(base)
    if base['finger_set'] == 'pinch':
        q['finger_set'] = 'tripod'
        q['press'] = ('thumb', 'index', 'middle')
        h = hand_template('tripod')
        for key in ('hand_open', 'hand_close'):
            q[key] = np.array(base.get(key, hand_template('pinch', base.get('aperture', 0.))[key]), copy=True)
            q[key][6:8] = h[key][6:8]
        q.pop('aperture', None)
    else:
        q['finger_set'] = 'pinch'
        q['press'] = ('thumb', 'index')
    plans.append(q)
    return plans


def nominal_force(obs, p, check=None):
    from risk_mvp.frontend.grasp_need import plan_need
    r = check if check is not None else kin.check(obs, p)
    need = plan_need(obs, p, r)
    if not np.isfinite(need):
        return float('inf')
    ticks = [v['tick'] for v in r['touch'].values()]
    lag = max(ticks)-min(ticks)
    # 先后接触和偏心增加旋转时维持接触所需的力。
    need *= 1. + lag/60. + r.get('contact_offset_m', 0.)/0.02
    need *= 1. + max(0., 0.008-r['gap_table_m'])/0.004
    # 合拢时碰支撑面会破坏接触；静态受力平衡未包含这项风险。
    need *= 4. if r['table_while_closing'] else 1.
    return float(need)


# 只保留训练组交叉检查后实际使用的非负不确定性余量。
CALIBRATION = np.array([0.00654594003709587, 0.17149368135918358,
                        0.9929472337723982, 0.06909319222427222])


def contact_uncertainty(obs, r, p, reference):
    from risk_mvp.frontend.api import FINGER_SETS
    last = max(v['tick'] for v in r['touch'].values())
    other = min(r['other_bodies_first'].values(), default=last)
    qa, qb = np.asarray(p['quat']), np.asarray(reference['quat'])
    angle = 2*np.arccos(np.clip(abs(qa@qb)/(np.linalg.norm(qa)*np.linalg.norm(qb)), 0., 1.))/np.pi
    press = tuple(p.get('press', FINGER_SETS[p['finger_set']]['fingers']))
    prior_press = tuple(reference.get('press', FINGER_SETS[reference['finger_set']]['fingers']))
    distance = np.linalg.norm(np.asarray(p['offset'])-np.asarray(reference['offset']))/0.01
    return np.array([max(0., last-other)/60., angle, float(press != prior_press), distance])


def required_force(obs, p, reference=None):
    r = kin.check(obs, p)
    need = nominal_force(obs, p, r)
    if not np.isfinite(need):
        return float('inf')
    # 额外手部接触、朝向与手型变化、腕部位移：校准静态接触模型的不确定性。
    reference = baseline_plan(obs) if reference is None else reference
    return float(need*np.exp(np.dot(CALIBRATION, contact_uncertainty(obs, r, p, reference))))


def candidates(obs):
    plans = pose_options(obs)
    return [(p, required_force(obs, p, plans[0])) for p in plans]


def plan(obs):
    return min(candidates(obs), key=lambda item: item[1])[0]


def retry(obs, report):
    if report['outcome'] == 'table':
        return baseline_retry(obs, report)
    ranked = sorted(candidates(obs), key=lambda item: item[1])
    return ranked[min(int(obs['attempt']), len(ranked)-1)][0]
