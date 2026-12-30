"""仅依赖测得几何的确定性抓姿候选。"""
import numpy as np
from risk_mvp.frontend.api import library_pose, validate
from risk_mvp.frontend.grasp_need import plan_need


def candidates(obs):
    pts = np.asarray(obs['points'], float)
    angles = np.arange(-90., 90., 15.)
    widths = np.array([np.ptp(pts[:, :2] @ np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])) for a in angles])
    yaw = float(angles[np.argmin(widths)])
    width = float(widths.min())
    aperture = float(np.clip((width - .035) / .07, 0., 1.))
    out = []
    for fs, turn, height in [('tripod',0,'M'), ('pinch',0,'M'), ('tripod',180,'M'), ('pinch',180,'M'),
                             ('tripod',0,'H'), ('pinch',0,'H'), ('tripod',180,'H'), ('pinch',180,'H')]:
        p = library_pose(obs, fs, yaw + turn, 0, height)
        p['aperture'] = aperture
        if np.linalg.norm(p['offset']) > .249:
            p['offset'] = np.asarray(p['offset']) * .249 / np.linalg.norm(p['offset'])
        _, error = validate(p)
        if error:
            raise ValueError(error)
        need = float(plan_need(obs, p))
        out.append((p, need if np.isfinite(need) else float('inf')))
    return out


def plan(obs):
    return min(candidates(obs), key=lambda pair: pair[1])[0]


def retry(obs, report):
    return None
