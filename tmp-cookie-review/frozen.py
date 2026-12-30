"""仅根据带噪点云生成抓姿；保留基础抓姿并比较几何候选。"""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from risk_mvp.frontend import api, grasp_need, kin
from risk_mvp.frontend.api import library_pose, HAND_LOWER, HAND_UPPER, quat_mul
from risk_mvp.grasp.library import FINGER_HAND_COLS


def posture(fs, aperture=0.0):
    h = api.hand_template(fs, aperture)
    return {key: h[key] for key in ('hand_open', 'hand_close')}


def fixed_posture(fs):
    h = posture(fs)
    start = 6 if fs == 'pinch' else 8
    for joints in h.values():
        joints[0] = 1.1
        joints[start:] = 0.0
    return h


def free_hand(p):
    opened, closed, _ = kin.hand_fields(p)
    q = dict(p, hand_open=opened, hand_close=closed)
    q.pop('aperture', None)
    return q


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


def pose_key(p):
    return (p['finger_set'], tuple(p['offset']), tuple(p['quat']), p.get('aperture', 0.),
            tuple(p.get('hand_open', ())), tuple(p.get('hand_close', ())))


def distinct_key(p):
    # 展开默认手型，消除四元数符号和浮点舍入导致的重复。
    opened, closed, _ = kin.hand_fields(p)
    quat = p['quat']
    if quat[np.argmax(np.abs(quat))] < 0.:
        quat = -quat
    values = np.concatenate([p['offset'], quat, opened, closed])
    return p['finger_set'], tuple(values.round(6))


class Search:
    """几何与检查结果仅在一次观测内共享。"""
    def __init__(self, obs):
        self.obs = obs
        self.geom = geometry(obs)
        self.com = np.asarray(obs['center']) + grasp_need.centroid(obs['points'])
        self.hull = kin.ObjectHull(obs)
        # 底面采样越多，最低点越可能低估桌高。仅用于合拢末段，保留原有进手桌隙。
        z = self.geom[0][:, 2]
        count = np.count_nonzero(z <= z.min() + 4 * api.POINT_NOISE_M)
        self.guard = api.POINT_NOISE_M * np.clip(np.sqrt(2 * np.log(count)), 1.5, 3.)
        self.checks = {}
        self.needs = {}
        self.balances = {}
        self.hands = {}
        self.arrivals = {}
        self.frames = {}
        self.tips = {}
        self.pads = {}

    def check(self, p):
        key = pose_key(p)
        if key not in self.checks:
            self.checks[key] = kin.check(self.obs, p, return_contact_pose=True)
        return self.checks[key]

    def need(self, p):
        key = pose_key(p)
        if key not in self.needs:
            self.needs[key] = nominal_force(self, self.check(p))
        return self.needs[key]

    def tip_frames(self, joints):
        """各远节是刚体，只需一次提取局部点云，后续只变换待检查的手指。"""
        key = tuple(joints)
        if key in self.frames:
            return self.frames[key]
        hand = kin.model()
        frames = hand.fk(joints)
        if not self.tips:
            bodies = hand.body_points(joints)
            for f, name in kin.DISTAL.items():
                frame = frames[name]
                self.tips[f] = (bodies[name] - frame[:3, 3]) @ frame[:3, :3]
                radius = np.linalg.norm(self.tips[f], axis=1)
                self.pads[f] = self.tips[f][radius >= radius.max() - 2 * kin.POINT_SPACING_M]
        self.frames[key] = {f: frames[name] for f, name in kin.DISTAL.items()}
        return self.frames[key]

    def closure(self, p):
        """估计各指贴合时刻、桌隙、残距及物体稍向下滑时新增的间隙。"""
        key = pose_key(p)
        if key in self.arrivals:
            return self.arrivals[key]
        r = self.check(p)
        opened, closed, fingers = kin.hand_fields(p)
        end = kin.close_ticks(p['finger_set'], opened)
        start = r['contact_pose']
        rot = kin.quat_mat(p['quat'])
        origin = self.obs['center'] + p['offset']
        # 凸包的外层容易受噪声影响。只外推一小段，未穿过噪声带时以采样末端为界。
        times, gaps, misses, release, previous = {}, {}, {}, {}, {}
        # 在手的坐标下让物体下移，等价于上移指腹。沿用同一批凸包平面距离，
        # 重新取整个远节的最近点，允许接触沿指腹移动。
        slip = 3 * api.POINT_NOISE_M
        shift = slip * self.hull.A[:, 2]
        pending = {f: list(FINGER_HAND_COLS[f]) for f in fingers}
        for dt in (0, 6, 12, 18):
            joints = start.copy()
            for f, cols in pending.items():
                travel = min(dt, end - r['touch'][f]['tick']) * kin.CLOSE_SPEED_RAD_S / kin.CONTROL_HZ
                joints[cols] += np.clip(closed[cols] - start[cols], -travel, travel)
            frames = self.tip_frames(joints)
            for f in tuple(pending):
                frame = frames[f]
                xyz = self.tips[f] @ (rot @ frame[:3, :3]).T + rot @ frame[:3, 3] + origin
                gap = float(xyz[:, 2].min() - self.hull.table_z)
                planes = xyz @ self.hull.A.T + self.hull.b
                near = planes.max(1)
                edge = near.min()
                dist = float(edge + api.POINT_NOISE_M)
                # 两个采样点的相对距离最多改变两倍滑移量。
                band = near <= edge + 2 * slip
                loss = (planes[band] + shift).max(1).min() - edge
                tick = min(end, r['touch'][f]['tick'] + dt)
                if dist <= 0. and f in previous:
                    t0, d0, g0, l0 = previous[f]
                    fraction = d0 / (d0 - dist)
                    tick = t0 + fraction * (tick - t0)
                    gap = g0 + fraction * (gap - g0)
                    loss = l0 + fraction * (loss - l0)
                if f not in misses or dist < misses[f]:
                    misses[f] = max(0., dist)
                    release[f] = max(0., loss - api.POINT_NOISE_M)
                gaps[f] = min(gaps.get(f, gap), gap)
                if dist <= 0. or dt == 18 or tick == end:
                    times[f] = tick
                    del pending[f]
                else:
                    previous[f] = tick, dist, gap, loss
            if not pending:
                break
        self.arrivals[key] = times, gaps, misses, release
        return self.arrivals[key]

    def open_points(self, p):
        opened = kin.hand_fields(p)[0]
        key = tuple(opened)
        if key not in self.hands:
            bodies = kin.model().body_points(opened)
            self.hands[key] = np.concatenate(list(bodies.values()))
        return self.hands[key]

    def table_gap(self, p):
        z = self.open_points(p) @ kin.quat_mat(p['quat'])[2]
        return round(float(z.min() + p['offset'][2] - self.geom[0][:, 2].min()), 4)

    def entry(self, p, axis, floor):
        """沿夹持轴寻找能保留抓取深度的进手位置，必要时增加张幅。"""
        best = None
        for wide in (False, True):
            q = p
            if wide:
                q = free_hand(p)
                opened = q['hand_open']
                straight = api.open_posture(p['finger_set'], 1.)
                # 保持对掌角和食指侧摆，只展开屈伸关节。
                cols = [1, 2, 4, 5]
                if p['finger_set'] != 'pinch':
                    cols.extend([6, 7, 8, 9, 10, 11])
                if np.all(straight[cols] >= opened[cols]):
                    break
                opened[cols] += 0.6 * np.minimum(0., straight[cols] - opened[cols])
            xyz = self.open_points(q) @ kin.quat_mat(q['quat']).T + self.obs['center'] + q['offset']
            table = max(0., self.hull.table_z + floor - xyz[:, 2].min())
            for dx, lift in self.clearances(xyz, axis):
                dz = max(table, lift)
                cost = dz + 0.65 * abs(dx) + 0.004 * wide
                if best is None or cost < best[0]:
                    off = q['offset'] + dx * axis + np.array([0., 0., dz])
                    best = cost, dict(q, offset=off)
                if lift <= table:
                    break
            if best[0] <= table + 0.004:
                break
        return best[1]

    def clearances(self, xyz, axis):
        # 将张手采样点的竖直射线与外扩凸包求交。上端点给出避开整条下降路径所需的抬升量。
        hull = self.hull
        margin = kin.TOUCH_TOL_M + api.POINT_NOISE_M
        low, high = hull.points.min(0), hull.points.max(0)
        reach = 0.014 * np.abs(axis[:2]) + 2 * margin
        near = ((xyz[:, :2] >= low[:2] - reach) & (xyz[:, :2] <= high[:2] + reach)).all(1)
        points = xyz[near & (xyz[:, 2] <= high[2] + 2 * margin)]
        if not len(points):
            yield 0., 0.
            return
        az = hull.A[:, 2]
        up, down = az > 1e-9, az < -1e-9
        flat = ~(up | down)
        slack = margin - hull.b - points @ hull.A.T
        along = hull.A @ axis
        for dx in (0., -0.006, 0.006, -0.014, 0.014):
            room = slack - dx * along
            top = (room[:, up] / az[up]).min(1)
            bottom = (room[:, down] / az[down]).max(1)
            hit = (top >= bottom) & (room[:, flat] >= 0.).all(1)
            yield dx, float(top[hit].max(initial=0.))


def placement(search):
    obs = search.obs
    points, center, widths, yaw, elongated = search.geom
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

def low_plan(search):
    obs = search.obs
    points, center, widths, yaw, _ = search.geom
    center = center.copy()
    yaw = float(np.argmin(widths) * 2.0)
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.0])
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
        p = library_pose(dict(obs, points=points - center), 'pinch', yaw, tilt, 'M')
        p['offset'] += center - 0.025 * axis
        p.update(fixed_posture('pinch'))
        p['offset'][2] += max(0.0, 0.008 - search.table_gap(p))
        candidates.append((grasp_score(search.check(p)), p))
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
    h = posture('pinch')
    for key in ('hand_open', 'hand_close'):
        h[key][0] = opp
        h[key][6:] = 0.0
    h['hand_open'][1:3] += thumb
    h['hand_open'][4:6] += index
    p.update(h)
    return p
PARAMS = [2.724970558344191, -47.28533453190369, -1.8233685313123917, -0.14748910094201984, -5.992496807351446, 1.1024630276183156, 0.0, 0.0]

def original_plan(search):
    obs = search.obs
    _, _, widths, _, _ = search.geom
    p = low_plan(search) if obs['height'] / widths.min() < 0.6 else placement(search)
    if obs['height'] / widths.min() > 1.4:
        candidates = [(grasp_score(search.check(p)) + 1.0, p)]
        for dz in (0.025, 0.05):
            q = dict(p, offset=p['offset'] + np.array([0.0, 0.0, dz]))
            candidates.append((grasp_score(search.check(q)) - 10 * dz, q))
        p = max(candidates, key=lambda x: x[0])[1]
    r = search.check(p)
    if r['predicted'] == 'ok':
        touch = r['touch']
        lag = touch['thumb']['tick'] - np.mean([v['tick'] for f, v in touch.items() if f != 'thumb'])
        span = np.ptp([v['point'][2] for v in touch.values()])
        if lag > 0 and span < 0.5 * widths.min():
            q = free_hand(p)
            q['hand_open'][1:3] = np.minimum(HAND_UPPER[1:3], q['hand_open'][1:3] + min(0.2, lag * 0.4 / 60))
            if search.check(q)['predicted'] == 'ok':
                return q
    return p

def narrow_plan(search, gap=0.001):
    obs = search.obs
    pts, c, w, yaw, elongated = search.geom
    p = library_pose(dict(obs, points=pts - c), 'pinch', yaw, -45, 'M')
    p['offset'] += c
    p.update(fixed_posture('pinch'))
    p['offset'][2] += gap - search.table_gap(p)
    r = search.check(p)
    latest = max([v['tick'] for v in r['touch'].values()], default=0)
    for finger, cols in [('thumb', [1, 2]), ('index', [4, 5])]:
        lag = max(0, latest - r['touch'].get(finger, {'tick': latest})['tick']) * 0.4 / 60.0
        amount = min(0.3, lag, float(np.min(p['hand_open'][cols] - np.asarray(HAND_LOWER)[cols])))
        p['hand_open'][cols] -= amount
    p['offset'][2] += gap - search.table_gap(p)
    return p

def baseline_plan(search):
    obs = search.obs
    pts, c, w, yaw, elongated = search.geom
    ratio = obs['height'] / w.min()
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.0])
    if obs['height'] < 0.035 and ratio < 0.8 and (w.max() < 0.1):
        x = list(PARAMS)
        x[1] = -60.0
        return thin_plan(obs, x)
    if w.min() < 0.045:
        return narrow_plan(search)
    if w.min() > 0.08 and ratio > 0.8:
        p = library_pose(dict(obs, points=pts - c), 'tripod', yaw, -45, 'M')
        p['offset'] += c - 0.04 * axis + np.array([0.0, 0.0, -0.01])
        p['aperture'] = 0.5
        p['offset'][2] += max(0.0, 0.008 - search.table_gap(p))
        return p
    if 0.5 < ratio < 0.85 and w.max() / w.min() < 1.8:
        scale = np.clip((w.min() - 0.05) / 0.02, 0.0, 1.0)
        p = library_pose(dict(obs, points=pts - c), 'wrap', yaw, -30, 'M')
        p['offset'] += c + (-0.015 - 0.01 * scale) * axis + np.array([0.0, 0.0, -0.01 * scale * np.clip((ratio - 0.5) / 0.2, 0.0, 1.0)])
        p['offset'][2] += max(0.0, 0.008 - search.table_gap(p))
        return p
    p = original_plan(search)
    if ratio > 2.0:
        cs = []
        for dz in (0.0, -0.04):
            q = dict(p, offset=p['offset'] + np.array([0.0, 0.0, dz]))
            r = search.check(q)
            score = grasp_score(r) - 100 * (r['predicted'] == 'ok') - 10000 * max(0.0, -r['gap_object_m'] - 0.006) - 100 * len(r['never_touched']) - 200 * (r['predicted'] == 'table') - 100 * dz
            cs.append((score, q))
        p = max(cs, key=lambda v: v[0])[1]
    return p

def contact_center(touch):
    # 拇指与对侧指群各占一半，三指抓取不会向双指侧偏移。
    opposite = [v['point'] for f, v in touch.items() if f != 'thumb']
    return 0.5 * (np.asarray(touch['thumb']['point']) + np.mean(opposite, axis=0))


def synchronize(p, touch):
    ticks = [v['tick'] for v in touch.values()]
    if max(ticks) - min(ticks) < 8:
        return p
    q = free_hand(p)
    opened = q['hand_open']
    target = max(12., 0.5 * (min(ticks) + max(ticks)))
    for finger, v in touch.items():
        cols = list(FINGER_HAND_COLS[finger])
        # 两个屈伸关节同量移动，尽量沿原合拢轨迹延后早触指、提前晚触指。
        delta = 0.8 * (v['tick'] - target) * kin.CLOSE_SPEED_RAD_S / kin.CONTROL_HZ
        lo = max(-0.22, np.max(HAND_LOWER[cols] - opened[cols]))
        hi = min(0.12, np.min(HAND_UPPER[cols] - opened[cols]))
        opened[cols] += np.clip(delta, lo, hi)
    return q


def retime(search, p, *, extend=False):
    """固定腕位和每指的合拢轨迹，平移各指的起始时刻。"""
    times, _, misses, _ = search.closure(p)
    reserve = extend and max(misses.values()) > 0.
    if max(times.values()) - min(times.values()) < 6 and not reserve:
        return p
    q = free_hand(p)
    opened = q['hand_open']
    touch = search.check(p)['touch']
    stride = kin.TICK_STRIDE
    step = stride * kin.CLOSE_SPEED_RAD_S / kin.CONTROL_HZ
    limits = {}
    for f in times:
        cols = list(FINGER_HAND_COLS[f])
        # 两个关节同移整数采样步，保留接触点的离散采样相位。晚指提前后仍有进手余量。
        delay = min(0.24, np.min(opened[cols] - HAND_LOWER[cols])) / step
        advance = min(0.4 if extend else 0.12, np.min(HAND_UPPER[cols] - opened[cols])) / step
        advance = min(advance, max(0., (touch[f]['tick'] - 12) / stride))
        limits[f] = np.floor(delay), np.floor(advance)
    earliest = max(t - limits[f][1] * stride for f, t in times.items())
    latest = min(t + limits[f][0] * stride for f, t in times.items())
    # 优先推迟早指。可达时段不相交时，两端各自移到最近的边界。
    target = min(latest, max(times.values())) if earliest <= latest else (earliest + latest) / 2
    if reserve:
        target = min(target, kin.close_ticks(p['finger_set'], opened) - 12)
    for f, tick in times.items():
        delay, advance = limits[f]
        delta = np.clip(np.rint((tick - target) / stride), -delay, advance)
        opened[list(FINGER_HAND_COLS[f])] += delta * step
    return q


def closing_options(search, p):
    """若一指贴桌，绕较高的触点抬低指，尽量不牺牲另一侧的抓取深度。"""
    yield retime(search, p)
    _, gaps, _, _ = search.closure(p)
    low = min(gaps, key=gaps.get)
    rise = min(0.007, search.guard - gaps[low])
    if rise <= 0.:
        return
    touch = search.check(p)['touch']
    high = max(gaps, key=gaps.get)
    anchor = np.asarray(touch[high]['point']) - search.obs['center']
    arm = np.asarray(touch[low]['point']) - touch[high]['point']
    axis = np.array([arm[1], -arm[0], 0.])
    span = np.linalg.norm(axis)
    q = dict(p, offset=p['offset'].copy())
    if span > 0.01:
        angle = np.degrees(np.arctan2(min(rise, gaps[high] - gaps[low]), span))
        turn = api.axis_quat(axis, min(8., angle))
        rot = kin.quat_mat(turn)
        q['quat'] = quat_mul(turn, p['quat'])
        q['offset'] = anchor + rot @ (p['offset'] - anchor)
        rise -= (rot @ arm - arm)[2]
    q['offset'][2] += max(0., rise)
    if np.linalg.norm(q['offset']) <= api.MAX_OFFSET_M and np.isfinite(search.need(q)):
        yield q
        yield retime(search, q)


def seat_contacts(search, p):
    """在有桌隙的一侧加深抓取。用各指可下降量拟合腕部的平移和小角度转动。"""
    r = search.check(p)
    _, gaps, misses, _ = search.closure(p)
    if search.obs['height'] > 1.4 * search.geom[2].min() and not any(misses.values()):
        return
    touch = r['touch']
    points = np.array([v['point'] for v in touch.values()])
    room = np.array([gaps[f] - search.guard for f in touch])
    # 目标在体心附近。擦过上缘的手指再留一层点云噪声的余量。
    extra = np.array([misses[f] + api.POINT_NOISE_M if misses[f] else 0. for f in touch])
    drop = np.clip(np.minimum(points[:, 2] - search.com[2] + extra, room), 0., 0.012)
    if drop.max() < 2 * api.POINT_NOISE_M:
        return
    center = points.mean(0)
    arms = points - center
    xy = arms[:, :2]
    # 对短力臂正则化，避免三指几乎共线时出现大幅翻腕。
    slope = np.linalg.solve(xy.T @ xy + 0.012**2 * np.eye(2), xy.T @ drop)
    turn = Rotation.from_rotvec(np.array([-slope[1], slope[0], 0.]) *
                                min(1., 0.17 / max(1e-9, np.linalg.norm(slope))))
    lowered = -(turn.apply(arms) - arms)[:, 2]
    dz = min(drop.mean(), (room - lowered).min())
    if (lowered + dz).max() < api.POINT_NOISE_M:
        return
    anchor = center - search.obs['center']
    offset = anchor + turn.apply(p['offset'] - anchor)
    offset[2] -= dz
    q = dict(p, offset=offset, quat=quat_mul(np.roll(turn.as_quat(), 1), p['quat']))
    axis = center - touch['thumb']['point']
    axis[2] = 0.
    if np.linalg.norm(axis) < 1e-6:
        return
    q = search.entry(q, axis / np.linalg.norm(axis), min(0.005, max(search.guard, r['gap_table_m'])))
    if np.linalg.norm(q['offset']) <= api.MAX_OFFSET_M and np.isfinite(search.need(q)):
        yield q
        yield retime(search, q, extend=True)


def move_patches(search, p, fingers, points, target):
    """线性化接触点随腕位、腕角和各指两处屈曲的变化，联合求小幅修正。"""
    start = search.check(p)['contact_pose']
    rot = kin.quat_mat(p['quat'])
    origin = search.obs['center'] + p['offset']
    pivot = points.mean(0)
    frames = search.tip_frames(start)
    cols = np.array([FINGER_HAND_COLS[f] for f in fingers])
    # 用典型步长缩放每一列，短力臂或关节近奇异时优先移动手腕。
    jac = np.zeros((len(fingers), 3, 6 + 2 * len(fingers)))
    jac[:, :, :3] = 0.005 * np.eye(3)
    jac[:, :, 3:6] = 0.08 * np.cross(np.eye(3), (points - pivot)[:, None, :]).transpose(0, 2, 1)
    # 不同手指的关节互不影响，两次正运动学就能求所有指的局部导数。
    for j in range(2):
        shifted = start.copy()
        shifted[cols[:, j]] += 1.e-4
        after = search.tip_frames(shifted)
        for i, f in enumerate(fingers):
            before = frames[f]
            local = before[:3, :3].T @ (rot.T @ (points[i] - origin) - before[:3, 3])
            diff = after[f] - before
            jac[i, :, 6 + 2*i + j] = 0.10 * rot @ (diff[:3, :3] @ local + diff[:3, 3]) / 1.e-4
    mat = jac.reshape(points.size, -1)
    step = mat.T @ np.linalg.solve(mat @ mat.T + api.POINT_NOISE_M**2 * np.eye(points.size),
                                   (target - points).ravel())
    step /= max(1., np.abs(step).max() / 1.5)
    q = free_hand(p)
    turn = Rotation.from_rotvec(0.08 * step[3:6])
    q['quat'] = quat_mul(np.roll(turn.as_quat(), 1), p['quat'])
    q['offset'] = pivot - search.obs['center'] + turn.apply(origin - pivot) + 0.005 * step[:3]
    # 在同一初触时刻改变两关节弯曲的比例。若一处越限，先同移两关节保留差值。
    opened = q['hand_open'][cols] + 0.10 * step[6:].reshape(-1, 2)
    lo = (HAND_LOWER[cols] - opened).max(1)
    hi = (HAND_UPPER[cols] - opened).min(1)
    q['hand_open'][cols] = np.clip(opened + np.clip(0., lo, hi)[:, None],
                                   HAND_LOWER[cols], HAND_UPPER[cols])
    return q


def patch_options(search, p):
    """在凸包上找更低或更对中的夹持截面，按各指目标改变合拢路径。"""
    r = search.check(p)
    touch = r['touch']
    fingers = tuple(touch)
    points = np.array([touch[f]['point'] for f in fingers])
    center = contact_center(touch)
    axis = center - touch['thumb']['point']
    axis[2] = 0.
    span = np.linalg.norm(axis)
    if span < kin.POINT_SPACING_M:
        return
    axis /= span
    side = np.array([-axis[1], axis[0], 0.])
    error = (search.com - center) @ side
    _, gaps, misses, release = search.closure(p)
    weak = np.array([misses[f] + release[f] for f in fingers])
    tilt = abs(touch['thumb']['point'][2] - center[2]) / span
    if not weak.any() and abs(error) < grasp_need.PATCH_M and tilt < 0.25:
        return

    # 上肩脱离时向体心高度靠拢，低于体心的支撑点尽量保留。
    room = np.array([gaps[f] - search.guard for f in fingers])
    level = min(center[2], search.com[2]) if weak.any() else center[2]
    dz = np.clip(level - points[:, 2] - 2 * weak, -0.010, 0.003)
    dz = np.maximum(dz, np.clip(-room, -0.010, 0.005))
    delta = np.broadcast_to(np.clip(error, -0.010, 0.010) * side, points.shape).copy()
    delta[:, 2] = dz
    # 在新高度沿夹持轴与外壳求交，随局部宽度调整开度，避免换截面后空夹。
    outward = np.array([-axis if f == 'thumb' else axis for f in fingers])
    rate = outward @ search.hull.A.T
    target = points.copy()
    for scale in (0.5, 1.):
        trial = points + scale * delta
        slack = 0.5 * kin.TOUCH_TOL_M - search.hull.b - trial @ search.hull.A.T
        reach = np.divide(slack, rate, out=np.full_like(slack, np.inf), where=rate > 1.e-8).min(1)
        # 若直线错过圆肩，保留较小位移的交点，仍无交点就不动该指。
        valid = (np.abs(reach) <= 0.008) & (rate * reach[:, None] <= slack + 1.e-9).all(1)
        target[valid] = trial[valid] + reach[valid, None] * outward[valid]
    if np.linalg.norm(target - points, axis=1).max() < api.POINT_NOISE_M:
        return
    q = move_patches(search, p, fingers, points, target)
    q = search.entry(q, axis, min(0.005, max(search.guard, r['gap_table_m'])))
    if np.linalg.norm(q['offset']) <= api.MAX_OFFSET_M and np.isfinite(search.need(q)):
        yield q
        yield retime(search, q, extend=True)


def refine(search, p, axis, floor):
    r = search.check(p)
    touch = r['touch']
    q = dict(p, offset=p['offset'].copy())
    if r['descend_touch_bodies'] or r['predicted'] == 'table':
        return search.entry(q, axis, floor)
    if r['never_touched'] == ['middle']:
        q = other_posture(q, keep_open=True)
    if 'thumb' in touch and len(touch) >= 2:
        error = search.com - contact_center(touch)
        side = np.array([-axis[1], axis[0], 0.])
        q['offset'] += np.clip(error @ side, -0.012, 0.012) * side
        q['offset'] += np.clip(error @ axis, -0.005, 0.005) * axis
        q['offset'][2] += np.clip(error[2], -0.035, 0.015)
        q = synchronize(q, touch)
    else:
        # 仅一侧触及时，向已触侧平移，使另一侧指尖更靠近物体。
        if touch:
            reached = np.mean([v['point'] for v in touch.values()], axis=0)
            q['offset'] += np.clip(0.35 * ((reached - search.com) @ axis), -0.012, 0.012) * axis
        q['offset'][2] -= min(0.020, max(0., r['gap_table_m'] - floor))
    return search.entry(q, axis, floor)


def other_posture(p, keep_open=False):
    if p['finger_set'] != 'pinch':
        if not keep_open and 'hand_close' not in p:
            return dict(p, finger_set='pinch')
        # 不让显式三指手型的中指在两指触物后继续弯向关节上限。
        q = free_hand(p)
        q['finger_set'] = 'pinch'
        q['hand_close'][6:8] = q['hand_open'][6:8]
        return q
    q = free_hand(p)
    q['finger_set'] = 'tripod'
    for key, joints in posture('tripod').items():
        q[key][6:8] = joints[6:8]
    return q


def pose_options(search):
    obs = search.obs
    pts, center, widths, yaw, _ = search.geom
    base = baseline_plan(search)
    yield base
    # 薄片分支可使用不同于最窄方向的夹持轴，由手腕旋转还原。
    neutral = library_pose(obs, base['finger_set'])
    base_axis = kin.quat_mat(base['quat']) @ kin.quat_mat(neutral['quat'])[0]
    floor = float(np.clip(0.16 * obs['height'], 0.003, 0.008))
    r = search.check(base)
    if r['predicted'] == 'ok' and not r['descend_touch_bodies'] and r['gap_table_m'] > 0.009:
        lower = dict(base, offset=base['offset'] - np.array([0., 0., 0.006]))
        yield search.entry(lower, base_axis, 0.003)
    else:
        yield refine(search, base, base_axis, floor)

    flipped = dict(base, offset=base['offset'].copy(),
                   quat=quat_mul(np.array([0., 0., 0., 1.]), base['quat']))
    flipped['offset'][:2] = 2 * center[:2] - flipped['offset'][:2]
    yield search.entry(flipped, -base_axis, min(floor, max(0.001, r['gap_table_m'])))
    yield search.entry(other_posture(base), base_axis, floor)

    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.])
    ratio = obs['height'] / max(widths.min(), 0.001)
    fs = 'pinch' if widths.min() < 0.045 or ratio < 0.6 else 'tripod'
    for tilt in (-60, -30, 0, 30):
        p = library_pose(dict(obs, points=pts-center), fs, yaw, tilt, 'M')
        p['offset'] += center - np.clip(0.4 * widths.min() - 0.01, 0.0, 0.03) * axis
        p.update(fixed_posture(fs))
        seed = search.entry(p, axis, floor)
        q = refine(search, seed, axis, floor)
        # 碰到物体不等于能抗重力。校正破坏可行性时保留同倾角的原姿态。
        if (search.check(seed)['predicted'] == 'ok' and not np.isfinite(search.need(q))
                and np.isfinite(search.need(seed))):
            q = seed
        yield q


def pad_frame(search, opened, fingers, curl):
    """给定预期弯曲量，用指端内缘的中点和间距建立夹持坐标系。"""
    joints = opened.copy()
    for f in fingers:
        joints[list(FINGER_HAND_COLS[f])] += curl
    frames = search.tip_frames(joints)
    tips = [search.pads[f] @ frames[f][:3, :3].T + frames[f][:3, 3] for f in fingers]
    thumb, *others = [pad.mean(0) for pad in tips]
    opposite = np.mean(others, axis=0)
    x = opposite - thumb
    span = np.linalg.norm(x)
    if span < 1e-8:
        return None
    x /= span
    # 双指绕夹持轴有一个自由度，令掌根朝上，随后再尝试侧倾。
    z = np.cross(x, others[1] - others[0]) if len(others) == 2 else x * (x @ thumb) - thumb
    length = np.linalg.norm(z)
    if length < 1e-8:
        return None
    z /= length
    if z @ thumb > 0.:
        z = -z
    mid = (thumb + opposite) / 2
    left = (tips[0] @ x).max()
    right = np.mean([(pad @ x).min() for pad in tips[1:]])
    mid += ((left + right) / 2 - mid @ x) * x
    return np.stack([x, np.cross(z, x), z]), mid, right - left, frames


def fit_open_hand(xyz, shadow, height):
    """在水平凸包外沿两侧移动张手。对每个横移量，由覆盖上缘的最低手部点限制下探。"""
    margin = kin.TOUCH_TOL_M + api.POINT_NOISE_M
    depth = min(0.038, 0.6 * height, height + xyz[:, 2].min() - 0.005)
    shift = np.arange(-8, 9) * (kin.POINT_SPACING_M / 2)
    near = xyz[xyz[:, 2] < depth + margin]
    # 每条边给出横移量的单侧界限，取交集得到各点在物体上方的区间。
    a, _, c = shadow.T
    slack = margin - c - near[:, :2] @ shadow[:, :2].T
    pos, neg = a > 1e-9, a < -1e-9
    upper = (slack[:, pos] / a[pos]).min(1)
    lower = (slack[:, neg] / a[neg]).max(1)
    blocked = (shift >= lower[:, None]) & (shift <= upper[:, None])
    blocked &= (slack[:, ~(pos | neg)] >= 0.).all(1)[:, None]
    reach = np.where(blocked, near[:, 2:3] - margin, depth).min(0, initial=depth)
    i = np.argmax(reach - 0.4 * np.abs(shift))
    return shift[i], reach[i]


def spread_options(search, basis, target):
    """改变对掌角、食指侧摆和参与夹持的手指，先筛掉手掌受阻或末节够不到的姿态。"""
    pts, _, widths, _, _ = search.geom
    top = target.copy()
    top[2] = pts[:, 2].max()
    shadow = ConvexHull(((pts - top) @ basis)[:, :2]).equations
    for fs in ('tripod', 'pinch'):
        options = []
        template = posture(fs, 1.)
        fingers = api.FINGER_SETS[fs]['fingers']
        for opposition in (0.65, 1.1, 1.55):
            for splay in (HAND_LOWER[3], HAND_UPPER[3]):
                hand = {k: v.copy() for k, v in template.items()}
                opened, closed = hand['hand_open'], hand['hand_close']
                opened[1] = HAND_LOWER[1]
                opened[[0, 3]] = closed[[0, 3]] = (opposition, splay)
                start = 8 if fs == 'tripod' else 6
                opened[start:] = closed[start:] = 0.
                # 用张开与部分合拢时的指间距插值，不再假设固定时刻能夹住。
                first = pad_frame(search, opened, fingers, 0.)
                last = pad_frame(search, opened, fingers, 0.46)
                if first is None or last is None:
                    continue
                span, end = first[2], last[2]
                curl = 0.46 * np.clip((span - widths.min()) / max(span - end, 0.001), 0.15, 1.)
                aligned = last if curl == 0.46 else pad_frame(search, opened, fingers, curl)
                if aligned is None:
                    continue
                frame, mid, _, frames = aligned
                p = dict(finger_set=fs, **hand)
                cloud = search.open_points(p) - mid
                tips = [search.tips[f] @ frames[f][:3, :3].T + frames[f][:3, 3] for f in fingers]
                for roll in ((0.,) if fs == 'tripod' else (-25., 0., 25.)):
                    rot = api.axis_mat([1., 0., 0.], roll) @ frame
                    dx, depth = fit_open_hand(cloud @ rot.T, shadow, search.obs['height'])
                    rot = basis @ rot
                    offset = top + basis[:, 0] * dx - rot @ mid
                    offset[2] -= depth
                    q = dict(p, quat=np.roll(Rotation.from_matrix(rot).as_quat(), 1), offset=offset)
                    # 在估计的合拢时刻，偏向各指同时靠近侧壁、指端越过上沿的方案。
                    origin = offset + search.obs['center']
                    distances = [search.hull.sdf(tip @ rot.T + origin).min() for tip in tips]
                    cost = max(np.abs(distances)) + 0.5 * np.ptp(distances) - 0.45 * depth
                    options.append((cost, depth, q))
        # 水平投影会高估圆肩物体的阻挡。只对入选的浅抓姿用三维凸包再求一次进手深度。
        for _, depth, q in sorted(options, key=lambda item: item[0])[:2]:
            desired = min(0.018, 0.4 * search.obs['height'])
            if depth < desired:
                q = dict(q, offset=q['offset'] - np.array([0., 0., desired - depth]))
                q = search.entry(q, basis[:, 0], 0.005)
            yield q
    yield from rim_options(search, basis, top, shadow)


def rim_options(search, basis, top, shadow):
    """宽物体再试偏转手掌和单侧预弯末节，比较两侧越过上沿后的合拢行程。"""
    height = search.obs['height']
    profile = ConvexHull((search.geom[0] - top) @ basis[:, [0, 2]]).equations
    fingers = ('thumb', 'index')
    template = posture('pinch', 1.)
    options = []
    for opp in (HAND_LOWER[0], 0.45, 1.25, HAND_UPPER[0]):
        for splay in (HAND_LOWER[3], HAND_UPPER[3]):
            for bend in ((0., 0.), (0.45, 0.), (0., 0.45)):
                hand = {k: v.copy() for k, v in template.items()}
                for joints in hand.values():
                    joints[[0, 3]] = opp, splay
                    joints[6:] = 0.
                opened = hand['hand_open']
                opened[1] = HAND_LOWER[1]
                opened[[2, 5]] = bend
                start = pad_frame(search, opened, fingers, 0.)
                if start is None:
                    continue
                middle = pad_frame(search, opened, fingers, 0.14)
                end = pad_frame(search, opened, fingers, 0.32)
                if middle is None or end is None:
                    continue
                frame, mid = middle[:2]
                p = dict(finger_set='pinch', **hand)
                cloud = search.open_points(p) - mid
                paths = []
                for f in fingers:
                    frames = [stage[3][f] for stage in (start, middle, end)]
                    paths.append(np.stack([search.tips[f] @ t[:3, :3].T + t[:3, 3] - mid for t in frames]))
                best = None
                for roll in (-50., 0., 50.):
                    rot = api.axis_mat([1., 0., 0.], roll) @ frame
                    dx, depth = fit_open_hand(cloud @ rot.T, shadow, height)
                    # 按竖直投影预筛，圆肩处只需跨过对应高度的轮廓，不能只触及顶面。
                    gaps = []
                    for path in paths:
                        xz = path @ rot[[0, 2]].T + [dx, -depth]
                        side = (xz @ profile[:, :2].T + profile[:, 2]).max(2)
                        above = xz[:, :, 1] + 2 * api.POINT_NOISE_M
                        gaps.append(np.maximum(side, above).min(1))
                    entry, contact, closed = np.array(gaps).T
                    cost = (max(0., kin.TOUCH_TOL_M - entry.min()) + np.abs(contact).max()
                            + max(0., closed.max() + api.POINT_NOISE_M) - 0.35 * depth)
                    if best is None or cost < best[0]:
                        best = cost, basis @ rot, dx, depth
                cost, rot, dx, depth = best
                offset = top + dx * basis[:, 0] - rot @ mid
                offset[2] -= max(depth, min(0.015, 0.4 * height))
                q = dict(p, quat=np.roll(Rotation.from_matrix(rot).as_quat(), 1), offset=offset)
                options.append((cost, q))
    for _, q in sorted(options, key=lambda item: item[0])[:3]:
        yield search.entry(q, basis[:, 0], 0.005)


def wide_options(search, base):
    """宽物体跨不过去时，保留三指末端平面对齐的候选，并扩展对掌姿态。"""
    obs = search.obs
    pts, _, widths, _, _ = search.geom
    r = search.check(base)
    if widths.min() <= 0.08 or base['finger_set'] != 'pinch':
        return
    if not r['never_touched'] and not r['descend_touch_bodies']:
        return
    yaw = 2. * np.argmin(widths)
    basis = api.yaw_mat(yaw)
    axis = basis[:, 0]
    # 用两侧支撑面定位，长向对准体心。末端只需越过上缘，不必伸到物体半高。
    target = search.com - obs['center']
    bounds = pts @ axis
    target += ((bounds.min() + bounds.max()) / 2 - target @ axis) * axis
    target[2] = pts[:, 2].max() - min(0.025, 0.4 * obs['height'])
    hand = posture('tripod', 1.)
    opened = hand['hand_open']
    opened[1] = HAND_LOWER[1]
    opened[[0, 3]] = hand['hand_close'][[0, 3]]
    opened[8:] = hand['hand_close'][8:] = 0.
    fingers = ('thumb', 'index', 'middle')
    for curl in (0.08, 0.20, 0.36):
        aligned = pad_frame(search, opened, fingers, curl)
        if aligned is None:
            continue
        frame, mid, _, _ = aligned
        rot = basis @ frame
        quat = np.roll(Rotation.from_matrix(rot).as_quat(), 1)
        p = dict(finger_set='tripod', quat=quat, offset=target - rot @ mid, **hand)
        yield search.entry(p, axis, 0.008)
    yield from spread_options(search, basis, target)


def nominal_force(search, r):
    if r['predicted'] != 'ok' or r['descend_touch_bodies']:
        return float('inf')
    # 分指同步常只改变初触时刻。若触点与法向相同，复用静力解，间隙仍逐姿态计算。
    key = tuple(sorted((f, tuple(v['point']), tuple(v['normal_in'])) for f, v in r['touch'].items()))
    if key not in search.balances:
        search.balances[key] = grasp_need.grasp_need(r['touch'], search.com)
    need = search.balances[key]
    if not np.isfinite(need):
        return float('inf')
    need *= 1. + max(0., 0.008-r['gap_table_m'])/0.004
    need *= 1. + max(0., kin.TOUCH_TOL_M + 2 * api.POINT_NOISE_M - r['gap_object_m']) / 0.006
    need *= 4. if r['table_while_closing'] else 1.
    return float(need)


CALIBRATION = np.array([0.00654594003709587, 0.17149368135918358,
                        0.35, 0.04])


def contact_uncertainty(r, p, reference):
    last = max(v['tick'] for v in r['touch'].values())
    other = min(r['other_bodies_first'].values(), default=last)
    qa, qb = np.asarray(p['quat']), np.asarray(reference['quat'])
    angle = 2*np.arccos(np.clip(abs(qa@qb)/(np.linalg.norm(qa)*np.linalg.norm(qb)), 0., 1.))/np.pi
    changed = api.FINGER_SETS[p['finger_set']]['fingers'] != api.FINGER_SETS[reference['finger_set']]['fingers']
    distance = np.linalg.norm(np.asarray(p['offset'])-np.asarray(reference['offset']))/0.01
    return np.array([max(0., last-other)/60., angle, float(changed), distance])


def required_force(search, p, reference, *, check_closure=True):
    need = search.need(p)
    if not np.isfinite(need):
        return float('inf')
    r = search.check(p)
    ticks = [v['tick'] for v in r['touch'].values()]
    lag = max(ticks) - min(ticks)
    if check_closure:
        times, gaps, misses, release = search.closure(p)
        # 在外层初触与内层贴合之间取较大的时差，只计一次。
        lag = max(lag, max(times.values()) - min(times.values()))
        need *= 1. + np.clip((search.guard - min(gaps.values())) / 0.006, 0., 1.)
        # 擦到容差外壳、但在采样窗口内始终未贴合的指，不能只按时差评价。
        need *= 1. + max(misses.values()) / (kin.TOUCH_TOL_M + api.POINT_NOISE_M)
        # 初触贴合仍可能在提起时离开上肩。直壁和下托面通常不会拉开间隙。
        need *= 1. + max(release.values()) / (kin.TOUCH_TOL_M + api.POINT_NOISE_M)
    offset = np.linalg.norm((contact_center(r['touch']) - search.com)[:2])
    need *= 1. + lag / kin.CONTROL_HZ + offset / 0.02
    return float(need*np.exp(np.dot(CALIBRATION, contact_uncertainty(r, p, reference))))


def candidates(obs):
    search = Search(obs)
    plans = {}

    def add(p):
        length = np.linalg.norm(p['offset'])
        if length > api.MAX_OFFSET_M:
            p = dict(p, offset=p['offset'] * ((api.MAX_OFFSET_M - 1e-6) / length))
        if api.validate(p)[1] is None:
            plans.setdefault(distinct_key(p), p)

    for p in pose_options(search):
        add(p)
    reference = next(iter(plans.values()))
    if not any(np.isfinite(search.need(p)) for p in plans.values()):
        for p in wide_options(search, reference):
            add(p)
        # 原姿态明显撞物且扩展后仍无解时，尝试修正已能进手、但静力不平衡的触点。
        if (search.check(reference)['gap_object_m'] < -kin.TOUCH_TOL_M
                and not any(np.isfinite(search.need(p)) for p in plans.values())):
            clear = [p for p in plans.values() if search.check(p)['predicted'] == 'ok'
                     and not search.check(p)['descend_touch_bodies']]
            if clear:
                seed = max(clear, key=lambda p: grasp_score(search.check(p)))
                for p in patch_options(search, seed):
                    add(p)
    # 先修正原先的首选，再用同一套合拢检查比较所有方案。
    best = min(plans.values(), key=lambda p: required_force(search, p, reference, check_closure=False))
    if np.isfinite(search.need(best)):
        for p in closing_options(search, best):
            add(p)
        # 考虑桌隙和贴合后首选可能改变。只对实际首选扩大同步范围并试探抓取深度。
        chosen = min(plans.values(), key=lambda p: required_force(search, p, reference))
        add(retime(search, chosen, extend=True))
        for p in seat_contacts(search, chosen):
            add(p)
        seated = min(plans.values(), key=lambda p: required_force(search, p, reference))
        for p in patch_options(search, seated):
            add(p)
    # 稳定排序，平分保留原先后次序，全无解仍由首个基础姿态兜底。
    scored = [(p, required_force(search, p, reference)) for p in plans.values()]
    return sorted(scored, key=lambda item: item[1])[:8]


def plan(obs):
    return min(candidates(obs), key=lambda item: item[1])[0]


def retry(obs, report):
    return None
