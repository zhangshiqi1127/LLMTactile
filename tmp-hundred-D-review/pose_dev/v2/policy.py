"""测得几何与接触静力学驱动的确定性抓姿搜索。"""
import numpy as np
from risk_mvp.frontend.api import library_pose, validate
from risk_mvp.frontend import kin
from risk_mvp.frontend.grasp_need import plan_need


def _evaluate(obs, p):
    r = kin.check(obs, p)
    n = float(plan_need(obs, p, check=r))
    if not np.isfinite(n):
        n = float('inf')
    # 不可行时仍保留最接近接触、且避开桌面的合法后备计划。
    bad = (8 * (r['predicted'] == 'table')
           + 5 * (r['predicted'] == 'pre_touch')
           + len(r['never_touched'])
           + 2 * r['table_while_closing'])
    if r['table_while_closing']:
        n = float('inf')
    return n, (not np.isfinite(n), n if np.isfinite(n) else bad)


def candidates(obs):
    pts = np.asarray(obs['points'], float)
    angles = np.arange(-90., 90., 5.)
    axes = np.c_[np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))]
    widths = np.ptp(pts[:, :2] @ axes.T, axis=0)
    yaw = float(angles[np.argmin(widths)])
    width = float(widths.min())
    aperture = float(np.clip((width - .045) / .08, 0., 1.))
    midpoint = (pts.max(0) + pts.min(0)) / 2
    out = []
    for fs in ('pinch', 'tripod'):
        for turn in (0., 180.):
            a = yaw + turn
            u = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a)), 0.])
            for dz in (-.012, .008):
                base = library_pose(obs, fs, a, 0, 'M')
                base['aperture'] = aperture
                base['offset'] = np.asarray(base['offset']) + midpoint + [0., 0., dz]
                best = None
                for dx, z in ((0., 0.), (-.012, 0.), (.012, 0.),
                              (0., -.008), (0., .008), (-.012, -.008), (.012, .008)):
                    p = dict(base)
                    off = base['offset'] + dx*u + np.array([0., 0., z])
                    if np.linalg.norm(off) > .249:
                        off = off * .249 / np.linalg.norm(off)
                    p['offset'] = off
                    _, error = validate(p)
                    if error:
                        raise ValueError(error)
                    need, score = _evaluate(obs, p)
                    if best is None or score < best[0]:
                        best = score, p, need
                out.append((best[1], best[2]))
    return out


def plan(obs):
    return min(candidates(obs), key=lambda pair: pair[1])[0]


def retry(obs, report):
    return None
