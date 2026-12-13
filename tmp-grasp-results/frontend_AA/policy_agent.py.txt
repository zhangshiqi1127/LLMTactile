"""Geometry-only placement with bounded kinematic candidate checks.

Keep the established narrow-axis and tall-body placements. Broad flat bodies
use freely opened fingers and centered opposing contacts. Rounded low caps
compare table-clearance poses; upright round bodies synchronize thumb arrival.
Kinematics only ranks candidates: simulation still decides reach, touch and hold.
"""
import numpy as np
from risk_mvp.frontend.api import library_pose, hand_template
from risk_mvp.frontend import kin


def geometry(obs):
    points = np.asarray(obs['points'], float)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    angles = np.linspace(0, np.pi, 90, endpoint=False)
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    widths = np.ptp(points[:, :2] @ axes.T, axis=0)
    # A circular top contour estimates the body center independently of protrusions.
    xy = points[points[:, 2] > points[:, 2].max()-.010, :2]
    if len(xy) >= 12:
        mask = np.ones(len(xy), dtype=bool)
        for _ in range(5):
            v = xy[mask]
            fit = np.linalg.lstsq(np.c_[2*v, np.ones(len(v))],
                                  np.sum(v*v, axis=1), rcond=None)[0]
            radii = np.linalg.norm(xy-fit[:2], axis=1)
            residual = np.abs(radii-np.median(radii))
            mask = residual <= max(.002, np.quantile(residual, .8))
        if (np.median(residual) < .002
                and abs(np.median(radii)-widths.min()/2) < .15*widths.min()):
            center[:2] = fit[:2]
    yaw = 0.
    elongated = widths.max() > 1.15*widths.min()
    if elongated:
        yaw = float(np.rad2deg(angles[np.argmin(widths)]))
        side = np.array([-np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))])
        support = (points[:, :2]-center[:2]) @ side
        # Tilt toward the shorter side to avoid lateral protrusions.
        if support.max()+support.min() > 0:
            yaw += 180.
    return points, center, widths, yaw, elongated


def placement(obs):
    points, center, widths, yaw, elongated = geometry(obs)
    # Low height relative to width: tilt for table clearance and bring the
    # grasp axis inward so the fingertips engage the sides, not only the top.
    if obs['height'] / widths.min() < .8:
        p = library_pose(dict(obs, points=points-center), 'wrap', yaw, -45, 'M')
        a = np.deg2rad(yaw)
        p['offset'] = p['offset'] + center - .015*np.array([np.cos(a), np.sin(a), 0.])
        return p
    fs = 'wrap' if elongated else 'tripod'
    p = library_pose(dict(obs, points=points-center), fs, yaw, -30 if elongated else 0, 'M')
    shift = -.005 * np.clip((obs['height']-.055)/.025, 0., 1.)
    a = np.deg2rad(yaw)
    p['offset'] = p['offset'] + center + shift*np.array([np.cos(a), np.sin(a), 1.])
    if obs['height'] / widths.min() > 1.4:
        p['offset'][2] += .025
        # Broader tall bodies need deeper opposing contact; narrow stems keep
        # the original placement. The correction varies continuously with width.
        inward = np.clip(widths.min() - .050, 0., .040)
        p['offset'] -= inward*np.array([np.cos(a), np.sin(a), 0.])
    return p


def baseline_plan(obs):
    p = placement(obs)
    points, center, widths, yaw, _ = geometry(obs)
    # Broad upright bodies share a shallow wrap. Half opening adds clearance
    # without the full extra closing travel; flat bodies keep the flat grasp.
    if widths.min() > .090 and obs['height'] / widths.min() >= .8:
        tilt = -20
        p = library_pose(dict(obs, points=points-center), 'wrap', yaw, tilt, 'M')
        a = np.deg2rad(yaw)
        p['offset'] += center - .040*np.array([np.cos(a), np.sin(a), 0.])
        p['offset'][2] += .010
        p['aperture'] = .5
    return p


def grasp_score(r):
    ticks = [v['tick'] for v in r['touch'].values()]
    spread = max(ticks, default=120) - min(ticks, default=0)
    return (100*(r['predicted'] == 'ok') + 10*r.get('opposition', -1)
            - 100*r.get('contact_offset_m', .1) - .02*spread
            - 10*r['table_while_closing'] + 200*min(r['gap_table_m'], .01))


def wide_flat_plan(obs):
    points, center, widths, yaw, _ = geometry(obs)
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.])
    candidates = []
    for tilt in (0, -30):
        for opposition in (1.1, 1.5):
            for inward in (.06,):
                for dz in (0.,):
                    p = library_pose(dict(obs, points=points-center), 'wrap', yaw, tilt, 'M')
                    p['offset'] += center - inward*axis
                    p['offset'][2] += dz
                    h = hand_template('wrap')
                    h['hand_open'] = np.zeros(12)
                    h['hand_open'][0] = opposition
                    h['hand_open'][1] = -.65
                    h['hand_close'][0] = opposition
                    h['hand_close'][8:] = 0.
                    p.update(h)
                    r = kin.check(obs, p)
                    candidates.append((grasp_score(r), p, r))
    score, p, r = max(candidates, key=lambda v: v[0])
    if r['predicted'] == 'ok':
        # Center the opposing contacts along the long axis, without changing
        # the grip width. Equal weight to each side of the grasp avoids bias
        # toward the side with two pressing fingers.
        contacts = r['touch']
        midpoint = (np.asarray(contacts['thumb']['point'])
                    + .5*(np.asarray(contacts['index']['point'])
                          + np.asarray(contacts['middle']['point'])))/2
        side = np.array([-axis[1], axis[0], 0.])
        shift = np.clip((midpoint-np.asarray(obs['center'])-center)@side, -.04, .04)
        q = dict(p, offset=p['offset']-shift*side)
        rq = kin.check(obs, q)
        return max([(score, p), (grasp_score(rq), q)], key=lambda v: v[0])[1]
    return p


def flat_plan(obs, baseline, prediction):
    points, center, widths, yaw, _ = geometry(obs)
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.])
    candidates = [(grasp_score(prediction)+1., baseline)]
    for tilt in (-30, -15, 0):
        for dz in (0., -.01):
            for inward in (.015,):
                p = library_pose(dict(obs, points=points-center), 'wrap', yaw, tilt, 'M')
                p['offset'] += center - inward*axis
                p['offset'][2] += dz
                candidates.append((grasp_score(kin.check(obs, p)), p))
    # Preserve aperture semantics, including the evaluator's closing duration.
    for aperture in (.5, 1.):
        p = dict(baseline, aperture=aperture)
        candidates.append((grasp_score(kin.check(obs, p)), p))
    return max(candidates, key=lambda v: v[0])[1]


def plan(obs):
    points, _, widths, yaw, elongated = geometry(obs)
    p = baseline_plan(obs)
    if obs['height']/widths.min() < .8:
        if widths.min() > .090:
            return wide_flat_plan(obs)
        axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))])
        top = points[points[:, 2] > points[:, 2].min()+.75*obs['height']]
        taper = np.ptp(top[:, :2]@axis)/np.ptp(points[:, :2]@axis)
        if taper < .8 and not elongated:
            r = kin.check(obs, p)
            if r.get('opposition', 0.) < .8 or r['gap_table_m'] < .005:
                return flat_plan(obs, p, r)
    elif not elongated and obs['height']/widths.min() <= 1.4:
        # A delayed thumb lets the opposite fingers tip a rounded object.
        # Limit this to similar-height opposing contacts; a large vertical
        # lever arm needs the original contact sequence. Pre-flex by the
        # measured delay at the common closing speed.
        r = kin.check(obs, p)
        if r['predicted'] == 'ok':
            touch = r['touch']
            lag = touch['thumb']['tick'] - .5*(touch['index']['tick'] + touch['middle']['tick'])
            contact_span = np.ptp([v['point'][2] for v in touch.values()])
            if lag > 15 and contact_span < .5*widths.min():
                h = hand_template(p['finger_set'], p.get('aperture', 0.))
                h['hand_open'][1:3] += min(.2, lag*.4/60)
                q = dict(p, **h)
                q.pop('aperture', None)
                if kin.check(obs, q)['predicted'] == 'ok':
                    return q

    return p


def retry(obs, report):
    p = plan(obs)
    attempt = obs['attempt']
    if report['outcome'] in ('pre_touch', 'table', 'ik_unreachable'):
        # Raise the open hand to clear the object or table before closing.
        p['offset'][2] += .025 * attempt
    else:
        # Engage the sides more deeply when a finger never reaches them.
        _, _, _, yaw, _ = geometry(obs)
        a = np.deg2rad(yaw)
        p['offset'] -= .010 * attempt * np.array([np.cos(a), np.sin(a), 0.])
    return p
