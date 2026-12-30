"""仅用测得几何搜索抓姿；用接触静力学估计单指需求。"""
import numpy as np
from risk_mvp.frontend.api import library_pose, validate, hand_template, axis_quat, axis_mat, quat_mul
from risk_mvp.frontend import kin
from risk_mvp.frontend.grasp_need import centroid, grasp_need


def _evaluate(obs, p, com):
    r = kin.check(obs, p)
    need = float('inf')
    if r['predicted'] == 'ok' and not r['table_while_closing'] and not r['descend_touch_bodies']:
        need = max(grasp_need(r['touch'], com + d, mu=.5, patch_m=.003)
                   for d in (np.zeros(3), np.array([.004, 0., 0.]), np.array([-.004, 0., 0.]),
                             np.array([0., .004, 0.]), np.array([0., -.004, 0.])))
    if not np.isfinite(need):
        need = float('inf')
    bad = (8 * (r['predicted'] == 'table') + 5 * (r['predicted'] == 'pre_touch')
           + len(r['never_touched']) + 2 * r['table_while_closing'])
    return need, (not np.isfinite(need), need if np.isfinite(need) else bad)


def _search(obs, fold):
    pts = np.asarray(obs['points'], float)
    angles = np.arange(-90., 90., 5.)
    axes = np.c_[np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))]
    widths = np.ptp(pts[:, :2] @ axes.T, axis=0)
    yaw = float(angles[np.argmin(widths)])
    aperture = float(np.clip((float(widths.min()) - .045) / .08, 0., 1.))
    midpoint = (pts.max(0) + pts.min(0)) / 2
    com = np.asarray(obs['center'], float) + centroid(pts)
    out = []
    for fs in ('tripod', 'pinch'):
        for turn in (0., 180.):
            a = yaw + turn
            u = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a)), 0.])
            transverse = np.array([-u[1], u[0], 0.])
            for pitch in (-15., 0.):
                base = library_pose(obs, fs, a, 0, 'M')
                rot = axis_mat(transverse, pitch)
                base['offset'] = rot @ base['offset'] + midpoint
                base['quat'] = quat_mul(axis_quat(transverse, pitch), base['quat'])
                hand = hand_template(fs, aperture)
                # 非受力手指收拢，给低矮形状留出桌面间隙。
                start = 6 if fs == 'pinch' else 8
                if fold:
                    hand['hand_open'][start:] = np.tile([1.45, 1.35], (12-start)//2)
                    hand['hand_close'][start:] = hand['hand_open'][start:]
                base.update(hand)
                best = None
                for dx, dz in ((0., 0.), (-.012, 0.), (.012, 0.), (0., -.015),
                               (0., .015), (-.012, -.015), (.012, .015)):
                    p = dict(base)
                    off = base['offset'] + dx*u + np.array([0., 0., dz])
                    if np.linalg.norm(off) > .249:
                        off = off * .249 / np.linalg.norm(off)
                    p['offset'] = off
                    _, error = validate(p)
                    if error:
                        raise ValueError(error)
                    need, score = _evaluate(obs, p, com)
                    if best is None or score < best[0]:
                        best = score, p, need
                out.append((best[1], best[2], best[0]))
    return out


def candidates(obs):
    pts = np.asarray(obs['points'], float)
    angles = np.deg2rad(np.arange(-90., 90., 5.))
    axes = np.c_[np.cos(angles), np.sin(angles)]
    width = max(float(np.ptp(pts[:, :2] @ axes.T, axis=0).min()), 1e-6)
    # 高而窄的形状优先展开非受力手指，减少靠近上部时的干涉。
    fold_first = float(obs['height']) <= 1.5 * width
    primary = _search(obs, fold_first)
    if any(np.isfinite(item[1]) for item in primary):
        chosen = primary
    else:
        secondary = _search(obs, not fold_first)
        # 所有候选不可行时，也按几何碰撞/缺失接触优先级保留合法后备。
        chosen = sorted(primary + secondary, key=lambda item: item[2])[:8]
    return [(p, need) for p, need, _ in chosen]


def plan(obs):
    return min(candidates(obs), key=lambda pair: pair[1])[0]


def retry(obs, report):
    return None
