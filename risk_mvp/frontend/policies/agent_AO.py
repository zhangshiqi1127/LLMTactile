"""PoseCoder of task grasp-AO: trained on the 12 training objects, then further on the crisp in its real-robot setup (5 cm cube, crest up)."""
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



def grasp_score(r):
    ticks = [v['tick'] for v in r['touch'].values()]
    spread = max(ticks, default=120)-min(ticks, default=0)
    return (100*(r['predicted'] == 'ok') + 10*r.get('opposition', -1)
            - 100*r.get('contact_offset_m', .1) - .02*spread
            - 20*r['table_while_closing'] + 200*min(r['gap_table_m'], .015))


def low_plan(obs):
    points, center, widths, yaw, _ = geometry(obs)
    yaw = float(np.argmin(widths)*2.)
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.])
    thin = obs['height']/widths.min() < .4
    side = np.array([-axis[1], axis[0], 0.])
    center[:2] = .5*((points@axis).min()+(points@axis).max())*axis[:2] + .5*((points@side).min()+(points@side).max())*side[:2]
    distance = np.abs((points-center) @ side)
    local = points[distance <= np.quantile(distance, .35)]
    projection = (local-center) @ axis
    bend = .5*(projection.min()+projection.max())
    if bend < 0.:
        yaw += 180.
        axis = -axis
    candidates = []
    for tilt in (-45, -30, -15, 0):
        for opposition in (1.1,):
            inward = .025
            p = library_pose(dict(obs, points=points-center), 'pinch', yaw, tilt, 'M')
            p['offset'] += center-inward*axis
            h = hand_template('pinch')
            h['hand_open'][0] = opposition
            h['hand_close'][0] = opposition
            # Straight auxiliary fingers clear the table during descent and
            # remain straight when the two active fingertips close.
            h['hand_open'][6:] = 0.
            h['hand_close'][6:] = 0.
            p.update(h)
            r = kin.check(obs, p)
            dz = max(0., .008-r['gap_table_m'])
            if dz > 0.:
                p['offset'][2] += dz
                r = kin.check(obs, p)
            candidates.append((grasp_score(r), p))
    return max(candidates, key=lambda x: x[0])[1]



def thin_plan(obs,x):
    yaw,tilt,dx,dy,dz,opp,thumb,index,force,adaptive=x
    pts=np.asarray(obs['points'])
    if adaptive:
        # Principal curvature direction from a quadratic fit to the observed cloud.
        X,Y,Z=(pts-pts.mean(0)).T
        a,b,c=np.linalg.lstsq(np.c_[X*X,2*X*Y,Y*Y,X,Y,np.ones(len(X))],Z,rcond=None)[0][:3]
        vec=np.linalg.eigh([[a,b],[b,c]])[1][:,1]
        yaw+=((np.degrees(np.arctan2(vec[1],vec[0]))+90)%180-90)
    angle=np.deg2rad(yaw)
    u=np.array([np.cos(angle),np.sin(angle),0.])
    v=np.array([-u[1],u[0],0.])
    basis=np.stack([u,v,[0.,0.,1.]])
    center=np.quantile(pts@basis.T,[.05,.95],axis=0).mean(0)@basis
    p=library_pose(dict(obs,points=pts-center),'pinch',yaw,tilt,'M')
    p['offset']+=center+np.array([dx,dy,dz])@basis*.001
    h=hand_template('pinch')
    for key in ('hand_open','hand_close'):
        h[key][0]=opp
        h[key][6:]=0.
    h['hand_open'][1:3]+=thumb
    h['hand_open'][4:6]+=index
    p.update(h,forces=dict(thumb=force,index=force))
    return p

PARAMS = [2.724970558344191, -47.28533453190369, -1.8233685313123917, -0.14748910094201984, -5.992496807351446, 1.1024630276183156, 0.0, 0.0, 0.3, 1.0]

def plan(obs):
    span = np.ptp(np.asarray(obs["points"]), axis=0)
    if span[2] < .026 and .039 < min(span[:2]) and max(span[:2]) < .075:
        return thin_plan(obs, PARAMS)

    _, _, widths, _, _ = geometry(obs)
    p = low_plan(obs) if obs['height']/widths.min() < .6 else placement(obs)
    if obs['height']/widths.min() > 1.4:
        # Tall bodies can hit the palm before the fingertips close. Compare
        # upward placements, keeping the original when it already clears.
        candidates = [(grasp_score(kin.check(obs, p))+1., p)]
        for dz in (.025, .050):
            q = dict(p, offset=p['offset']+np.array([0., 0., dz]))
            candidates.append((grasp_score(kin.check(obs, q))-10*dz, q))
        p = max(candidates, key=lambda x: x[0])[1]
    r = kin.check(obs, p)
    if r['predicted'] == 'ok':
        touch = r['touch']
        lag = touch['thumb']['tick']-np.mean([v['tick'] for f, v in touch.items() if f != 'thumb'])
        span = np.ptp([v['point'][2] for v in touch.values()])
        if lag > 0 and span < .5*widths.min():
            h = hand_template(p['finger_set'], p.get('aperture', 0.))
            h['hand_open'] = np.array(p.get('hand_open', h['hand_open']), copy=True)
            h['hand_close'] = np.array(p.get('hand_close', h['hand_close']), copy=True)
            h['hand_open'][1:3] += min(.2, lag*.4/60)
            q = dict(p, **h)
            q.pop('aperture', None)
            if kin.check(obs, q)['predicted'] == 'ok':
                return q
    return p


def retry(obs, report):
    # No retry improved the validated first-attempt result. Keep a single,
    # geometry-checked attempt instead of an object-sparse retry branch.
    return None
