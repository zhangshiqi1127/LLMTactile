"""仅根据带噪点云生成抓姿；保留基础抓姿并比较几何候选。"""
import numpy as np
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


def bounds(x):
    # 面积采样的极端点容易受噪声影响。仅对手型、轴向和目标位置做截尾。
    return np.quantile(x, [0.0015, 0.9985], axis=0)


def geometry(obs):
    points = np.asarray(obs['points'], float)
    low, high = bounds(points)
    center = (low + high) / 2
    angles = np.linspace(0, np.pi, 90, endpoint=False)
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    widths = np.ptp(bounds(points[:, :2] @ axes.T), axis=0)
    xy = points[points[:, 2] > high[2] - 0.01, :2]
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
        if bounds(support).sum() > 0:
            yaw += 180.0
    return (points, center, widths, yaw, elongated)


def pose_key(p):
    return (p['finger_set'], tuple(p['offset']), tuple(p['quat']), p.get('aperture', 0.),
            tuple(p.get('hand_open', ())), tuple(p.get('hand_close', ())),
            tuple(p.get('approach', api.APPROACH_DEFAULT)))


def distinct_key(p):
    # 展开默认手型，消除四元数符号和浮点舍入导致的重复。
    opened, closed, _ = kin.hand_fields(p)
    quat = p['quat']
    if quat[np.argmax(np.abs(quat))] < 0.:
        quat = -quat
    values = np.concatenate([p['offset'], quat, opened, closed, p.get('approach', api.APPROACH_DEFAULT)])
    return p['finger_set'], tuple(values.round(6))


class Search:
    """几何与检查结果仅在一次观测内共享。"""
    def __init__(self, obs):
        self.obs = obs
        self.geom = geometry(obs)
        self.com = np.asarray(obs['center']) + grasp_need.centroid(obs['points'])
        self.surface = kin.ObjectHull(obs)
        self.guard = kin.TOUCH_TOL_M
        self.bottom, self.top = bounds(self.geom[0][:, 2])
        self.height = self.top - self.bottom
        # 环境点已在世界系。按各自有限的占地计算竖直余量，允许手指落到支座侧面。
        env = np.asarray(obs['env_points'])
        above = env[:, 2] > self.surface.env.table_z + 1.e-6
        self.supports = [(p[:, :2].min(0), p[:, :2].max(0), p[:, 2].max())
                         for p in (env[~above], env[above]) if len(p)]
        self.build_entry_map()
        self.checks = {}
        self.needs = {}
        self.balances = {}
        self.hands = {}
        self.arrivals = {}
        self.patches = {}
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
        # 从首次进入接触容差带继续短程合拢，检查能否实际贴合。
        times, gaps, misses, release, previous = {}, {}, {}, {}, {}
        # 物体下滑等价于指腹相对上移。两次均查整段指腹，允许最近点改变。
        shift = np.array([0., 0., 3 * api.POINT_NOISE_M])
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
                gap = float(self.surface.env.gap(xyz).min())
                edge = float(self.surface.sdf(xyz).min())
                dist = edge + 0.5 * api.POINT_NOISE_M
                loss = float(self.surface.sdf(xyz + shift).min()) - edge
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

    def slip_gaps(self, pads, *, incremental=False):
        """物体下滑时，原触点邻域在短程跟进后还差多少才能贴合。"""
        xyz = np.concatenate(pads)
        starts = np.cumsum([0] + [len(p) for p in pads[:-1]])
        dz = api.POINT_NOISE_M * np.array([0., 2., 5.])
        probes = xyz[None] + dz[:, None, None] * np.array([0., 0., 1.])
        d = self.surface.sdf(probes.reshape(-1, 3)).reshape(len(dz), -1)
        gaps = np.minimum.reduceat(d, starts, axis=1)
        # 静止时要越过噪声壳，最大位移处容许半层测量误差。
        gaps -= api.POINT_NOISE_M * np.array([[-0.5], [0.], [0.5]])
        if incremental:
            # 静止残距和环境间隙已在合拢时单独计算。
            return np.maximum(0., gaps.max(0) - np.maximum(0., gaps[0]))
        block = -np.minimum.reduceat(self.surface.env.gap(xyz), starts)
        return np.maximum(0., np.maximum(gaps.max(0), block))

    def contact_patches(self, p):
        """保存初触和跟进时的同一片指腹，不能靠远处的另一段指节补上空隙。"""
        key = pose_key(p)
        if key in self.patches:
            return self.patches[key]
        r = self.check(p)
        times = self.closure(p)[0]
        opened, closed, _ = kin.hand_fields(p)
        end = kin.close_ticks(p['finger_set'], opened)
        start = r['contact_pose']
        follow = start.copy()
        for f, t in r['touch'].items():
            cols = list(FINGER_HAND_COLS[f])
            ticks = min(end, times[f] + 2 * kin.TICK_STRIDE) - t['tick']
            travel = ticks * kin.CLOSE_SPEED_RAD_S / kin.CONTROL_HZ
            follow[cols] += np.clip(closed[cols] - start[cols], -travel, travel)
        rot = kin.quat_mat(p['quat'])
        origin = self.obs['center'] + p['offset']
        first, later = self.tip_frames(start), self.tip_frames(follow)
        before, after = [], []
        for f, t in r['touch'].items():
            a, b = first[f], later[f]
            xyz = self.tips[f] @ (rot @ a[:3, :3]).T + rot @ a[:3, 3] + origin
            distance = np.linalg.norm(xyz - t['point'], axis=1)
            keep = distance <= distance.min() + 3 * kin.POINT_SPACING_M
            before.append(xyz[keep])
            after.append(self.tips[f][keep] @ (rot @ b[:3, :3]).T + rot @ b[:3, 3] + origin)
        self.patches[key] = before, after, self.slip_gaps(after, incremental=True)
        return self.patches[key]

    def open_points(self, p):
        opened = kin.hand_fields(p)[0]
        key = tuple(opened)
        if key not in self.hands:
            bodies = kin.model().body_points(opened)
            self.hands[key] = np.concatenate(list(bodies.values()))
        return self.hands[key]

    def build_entry_map(self):
        """只为竖直进手预筛，取测量距离场每列的首个遮挡高度。空孔不填平。"""
        points = self.geom[0] + self.obs['center']
        margin = kin.TOUCH_TOL_M + api.POINT_NOISE_M
        lo, hi = points.min(0) - 2 * margin, points.max(0) + 2 * margin
        self.pitch = max(0.0016, (hi - lo).max() / 180)
        self.origin = lo[:2]
        shape = np.ceil((hi[:2] - lo[:2]) / self.pitch).astype(int) + 1
        xy = np.indices(shape).reshape(2, -1).T * self.pitch + self.origin
        xyz = np.column_stack([xy, np.full(len(xy), hi[2])])
        roof = np.full(len(xy), -np.inf)
        active = np.arange(len(xy))
        step = 0.003
        previous = np.full(len(xy), margin + step)
        for z in np.arange(hi[2], lo[2], -step):
            xyz[active, 2] = z
            d = self.surface.sdf(xyz[active])
            hit = d <= margin
            # 在相邻两次测量之间插值，避免为每个候选反复扫整条射线。
            roof[active[hit]] = z + step * (margin - d[hit]) / np.maximum(
                previous[hit] - d[hit], 1.e-8)
            active, previous = active[~hit], d[~hit]
            if not len(active):
                break
        self.roof = roof.reshape(shape)

    def heights(self, xy):
        i, j = np.rint((xy - self.origin) / self.pitch).astype(int).T
        nx, ny = self.roof.shape
        inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        z = np.full(len(i), -np.inf)
        z[inside] = self.roof[i[inside], j[inside]]
        return z

    def env_lift(self, xyz, floor):
        # 侧壁附近的最短距离可能沿水平方向，不能直接用它当竖直抬升量。
        x, y, z = xyz.T
        lift = -np.inf
        for lo, hi, top in self.supports:
            inside = ((x >= lo[0] - floor) & (x <= hi[0] + floor) &
                      (y >= lo[1] - floor) & (y <= hi[1] + floor))
            lift = max(lift, top + floor - z[inside].min(initial=np.inf))
        return lift

    def floor_adjustment(self, p, floor):
        xyz = self.open_points(p) @ kin.quat_mat(p['quat']).T + self.obs['center'] + p['offset']
        return max(-0.020, self.env_lift(xyz, floor))

    def lift(self, xyz, floor):
        return max(self.env_lift(xyz, floor), (self.heights(xyz[:, :2]) - xyz[:, 2]).max())

    def fit_entry(self, hands, turn, target, *, allow_side=False):
        """比较预张幅。上沿挡住竖直路径时，另试从局部外侧斜向进手。"""
        if len(hands) == 1 and not allow_side:
            p, cloud = hands[0]
            return max(0., self.lift(cloud @ turn.T + target, self.guard)), p
        margin = self.guard + 2 * api.POINT_NOISE_M
        ceiling = max(self.obs['center'][2] + self.top, max(s[2] for s in self.supports)) + 2 * margin
        radial = target - self.com
        radial[2] = 0.
        radius = np.linalg.norm(radial)
        best = None
        for p, cloud in hands:
            xyz = cloud @ turn.T + target
            dz = max(0., self.lift(xyz, self.guard))
            # 同样能下探时，比较最低一批手部点到物体的间隙，包括非施力指。
            near = xyz[xyz[:, 2] <= ceiling]
            cost = dz
            if len(hands) > 1 and dz <= 0.014 and len(near):
                gap = self.surface.sdf(near + [0., 0., dz]).min()
                cost += max(0., margin - gap)
            if best is None or cost < best[0]:
                best = cost, dz, p
            if not allow_side or dz < margin or radius < 0.015:
                continue
            rise = max(0., self.env_lift(xyz, self.guard))
            if rise + self.guard >= min(best[0], 0.014) or not len(near):
                continue
            approach = 0.070 * radial / radius + [0., 0., 0.050]
            # 仅作预筛。入选后 kin.check 仍沿完整路径逐段检查。
            for s in (0., 0.12, 0.3, 0.6, 1.):
                probe = near + [0., 0., rise] + s * approach
                if self.surface.sdf(probe).min() <= self.guard or self.surface.env.gap(probe).min() < self.guard:
                    break
            else:
                best = rise + self.guard, rise, dict(p, approach=approach)
        return best[1], best[2]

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
            for dx in (0., -0.003, 0.003, -0.006, 0.006, -0.010, 0.010, -0.014, 0.014):
                penalty = 0.65 * abs(dx) + 0.004 * wide
                if best is not None and penalty >= best[0]:
                    break
                dz = max(0., self.lift(xyz + dx * axis, floor))
                cost = dz + penalty
                if best is None or cost < best[0]:
                    off = q['offset'] + dx * axis + np.array([0., 0., dz])
                    best = cost, dict(q, offset=off)
            if best[0] <= 0.004:
                break
        return best[1]


def template_pose(obs, fs, yaw, tilt):
    p = library_pose(obs, fs, yaw, tilt, 'M')
    # 模板 M 只使用夹持轴宽度，消去孤立极值引入的腕位偏移。
    axis = api.yaw_mat(yaw)[:, 0]
    projection = obs['points'] @ axis
    p['offset'] += 0.5 * (np.ptp(bounds(projection)) - np.ptp(projection)) * axis
    return p


def placement(search):
    obs = search.obs
    points, center, widths, yaw, elongated = search.geom
    if search.height / widths.min() < 0.8:
        p = template_pose(obs, 'wrap', yaw, -45)
        a = np.deg2rad(yaw)
        p['offset'] = p['offset'] + center - 0.015 * np.array([np.cos(a), np.sin(a), 0.0])
        return p
    fs = 'wrap' if elongated else 'tripod'
    p = template_pose(obs, fs, yaw, -30 if elongated else 0)
    shift = -0.005 * np.clip((search.height - 0.055) / 0.025, 0.0, 1.0)
    a = np.deg2rad(yaw)
    p['offset'] = p['offset'] + center + shift * np.array([np.cos(a), np.sin(a), 1.0])
    if search.height / widths.min() > 1.4:
        p['offset'][2] += 0.025
        inward = np.clip(widths.min() - 0.05, 0.0, 0.04)
        p['offset'] -= inward * np.array([np.cos(a), np.sin(a), 0.0])
    return p

def clear_contact(r):
    return r['predicted'] == 'ok' and not r['descend_touch_bodies'] and not r['table_while_closing']


def grasp_score(r):
    ticks = [v['tick'] for v in r['touch'].values()]
    spread = max(ticks, default=120) - min(ticks, default=0)
    return (100 * clear_contact(r) + 10 * r.get('opposition', -1)
            - 100 * r.get('contact_offset_m', 0.1) - 0.02 * spread
            - 20 * r['table_while_closing'] + 200 * min(r['gap_table_m'], 0.015))

def low_plan(search):
    obs = search.obs
    points, center, widths, yaw, _ = search.geom
    center = center.copy()
    yaw = float(np.argmin(widths) * 2.0)
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.0])
    side = np.array([-axis[1], axis[0], 0.0])
    center[:2] = bounds(points @ axis).mean() * axis[:2] + bounds(points @ side).mean() * side[:2]
    distance = np.abs((points - center) @ side)
    local = points[distance <= np.quantile(distance, 0.35)]
    projection = (local - center) @ axis
    bend = bounds(projection).mean()
    if bend < 0.0:
        yaw += 180.0
        axis = -axis
    candidates = []
    for tilt in (-45, -30, -15, 0):
        p = template_pose(obs, 'pinch', yaw, tilt)
        p['offset'] += center - 0.025 * axis
        p.update(fixed_posture('pinch'))
        p['offset'][2] += max(0.0, search.floor_adjustment(p, 0.008))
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
    p = template_pose(obs, 'pinch', yaw, tilt)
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
    p = low_plan(search) if search.height / widths.min() < 0.6 else placement(search)
    if search.height / widths.min() > 1.4:
        candidates = [(grasp_score(search.check(p)) + 1.0, p)]
        for dz in (0.025, 0.05):
            q = dict(p, offset=p['offset'] + np.array([0.0, 0.0, dz]))
            candidates.append((grasp_score(search.check(q)) - 10 * dz, q))
        p = max(candidates, key=lambda x: x[0])[1]
    r = search.check(p)
    if clear_contact(r):
        touch = r['touch']
        lag = touch['thumb']['tick'] - np.mean([v['tick'] for f, v in touch.items() if f != 'thumb'])
        span = np.ptp([v['point'][2] for v in touch.values()])
        if lag > 0 and span < 0.5 * widths.min():
            q = free_hand(p)
            q['hand_open'][1:3] = np.minimum(HAND_UPPER[1:3], q['hand_open'][1:3] + min(0.2, lag * 0.4 / 60))
            if clear_contact(search.check(q)):
                return q
    return p

def narrow_plan(search, gap=0.001):
    obs = search.obs
    pts, c, w, yaw, elongated = search.geom
    p = template_pose(obs, 'pinch', yaw, -45)
    p['offset'] += c
    p.update(fixed_posture('pinch'))
    p['offset'][2] += search.floor_adjustment(p, gap)
    r = search.check(p)
    latest = max([v['tick'] for v in r['touch'].values()], default=0)
    for finger, cols in [('thumb', [1, 2]), ('index', [4, 5])]:
        lag = max(0, latest - r['touch'].get(finger, {'tick': latest})['tick']) * 0.4 / 60.0
        amount = min(0.3, lag, float(np.min(p['hand_open'][cols] - np.asarray(HAND_LOWER)[cols])))
        p['hand_open'][cols] -= amount
    p['offset'][2] += search.floor_adjustment(p, gap)
    return p

def baseline_plan(search):
    obs = search.obs
    pts, c, w, yaw, elongated = search.geom
    ratio = search.height / w.min()
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.0])
    if search.height < 0.035 and ratio < 0.8 and (w.max() < 0.1):
        x = list(PARAMS)
        x[1] = -60.0
        return thin_plan(obs, x)
    if w.min() < 0.045:
        return narrow_plan(search)
    if w.min() > 0.08 and ratio > 0.8:
        p = template_pose(obs, 'tripod', yaw, -45)
        p['offset'] += c - 0.04 * axis + np.array([0.0, 0.0, -0.01])
        p['aperture'] = 0.5
        p['offset'][2] += max(0.0, search.floor_adjustment(p, 0.008))
        return p
    if 0.5 < ratio < 0.85 and w.max() / w.min() < 1.8:
        scale = np.clip((w.min() - 0.05) / 0.02, 0.0, 1.0)
        p = template_pose(obs, 'wrap', yaw, -30)
        p['offset'] += c + (-0.015 - 0.01 * scale) * axis + np.array([0.0, 0.0, -0.01 * scale * np.clip((ratio - 0.5) / 0.2, 0.0, 1.0)])
        p['offset'][2] += max(0.0, search.floor_adjustment(p, 0.008))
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
    r = search.check(p)
    if r['other_bodies_first']:
        # 对掌、侧摆或非施力指在闭合开始时转动，可能先于指腹碰物。
        # 试一次保持这些关节的张手角，保留包络抓的延迟屈曲。
        q = free_hand(p)
        opened, closed, fingers = kin.hand_fields(q)
        driven = {j for f in fingers for j in FINGER_HAND_COLS[f]}
        for j in range(len(opened)):
            if j not in driven and (j in (0, 3) or closed[j] - opened[j] <= kin.AUX_MIN_RAD):
                q['hand_close'][j] = opened[j]
        if not np.array_equal(closed, q['hand_close']):
            yield q
    if r['table_while_closing']:
        # 全手的最小间隙可能来自闭合途中的近节，单看终态指腹会漏掉。
        q = dict(p, offset=p['offset'] + [0., 0., min(0.018, search.guard - r['gap_closing_m'])])
        if np.linalg.norm(q['offset']) <= api.MAX_OFFSET_M and np.isfinite(search.need(q)):
            yield q
            yield retime(search, q)
    else:
        yield retime(search, p)
    _, gaps, _, _ = search.closure(p)
    low = min(gaps, key=gaps.get)
    rise = min(0.007, search.guard - gaps[low])
    if rise <= 0.:
        return
    touch = r['touch']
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
    if search.height > 1.4 * search.geom[2].min() and not any(misses.values()):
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


def open_earlier(p):
    """沿原合拢轨迹向前多留一段张幅，尽量保持各指初触时差。"""
    q = free_hand(p)
    opened = q['hand_open']
    step = kin.TICK_STRIDE * kin.CLOSE_SPEED_RAD_S / kin.CONTROL_HZ
    for f in api.FINGER_SETS[p['finger_set']]['fingers']:
        cols = list(FINGER_HAND_COLS[f])
        room = (opened[cols] - HAND_LOWER[cols]).min()
        opened[cols] -= min(6, np.floor(room / step)) * step
    return q


def support_options(search, p):
    """围绕当前两侧触点调整抓深。允许一侧下探到支座旁，另一侧保持高度。"""
    r = search.check(p)
    touch = r['touch']
    wider = open_earlier(p)
    hands = [p]
    if not np.array_equal(kin.hand_fields(p)[0], wider['hand_open']):
        hands.append(wider)
        if r['gap_object_m'] < search.guard + 2 * api.POINT_NOISE_M:
            yield wider
    before, after, gaps = search.contact_patches(p)
    center = contact_center(touch)
    width = search.geom[2].min()
    thin = len(touch) == 2 and search.height < min(0.045, 0.75 * width)
    # 宽口物体两侧均贴近上沿时，短距离跟进也可能低估滑脱风险。
    depth_below_top = search.obs['center'][2] + search.top - center[2]
    shallow = width > search.height and depth_below_top < 0.25 * search.height
    _, _, misses, release = search.closure(p)
    if (not thin and not shallow and gaps.max() < api.POINT_NOISE_M
            and max(misses.values()) < api.POINT_NOISE_M
            and max(release.values()) < 0.5 * api.POINT_NOISE_M):
        return
    axis = center - touch['thumb']['point']
    axis[2] = 0.
    span = 2 * np.linalg.norm(axis)
    if span < 2 * kin.POINT_SPACING_M:
        return
    axis /= span / 2
    side = np.array([-axis[1], axis[0], 0.])
    thumb = tuple(touch).index('thumb')
    other = np.arange(len(touch)) != thumb
    wrist = search.obs['center'] + p['offset'] - center
    rot = kin.quat_mat(p['quat'])
    entries = [(q, search.open_points(q) @ rot.T + wrist) for q in hands]
    depth = np.clip(0.20 * search.height, 0.004, 0.010)
    options = []
    for left, right in ((depth, depth), (depth, 0.), (0., depth), (depth/2, depth/2)):
        tilt = np.clip(np.arctan2(right - left, span), -0.18, 0.18)
        for roll in ((0., -12., 12.) if len(touch) == 2 else (0.,)):
            turn = Rotation.from_rotvec(tilt * side).as_matrix() @ api.axis_mat(axis, roll)
            target = center - [0., 0., (left + right) / 2]
            first = [(xyz - center) @ turn.T for xyz in before]
            # 下移后两侧宽度未必对称。把较大的一侧残距分给对侧。
            d = np.array([search.surface.sdf(xyz + target).min() for xyz in first])
            target += np.clip((d[thumb] - d[other].mean()) / 2, -0.005, 0.005) * axis
            rise, hand = search.fit_entry(entries, turn, target)
            if rise >= max(left, right):
                continue
            target[2] += rise
            pads = [(xyz - center) @ turn.T + target for xyz in after]
            slip = search.slip_gaps(pads)
            d = np.array([search.surface.sdf(xyz + target).min() for xyz in first])
            cost = (slip.max() + 0.5 * np.ptp(d) + 0.35 * abs(d - search.guard).max()
                    + 0.25 * rise + 0.0005 * (roll != 0.))
            quat = quat_mul(np.roll(Rotation.from_matrix(turn).as_quat(), 1), p['quat'])
            offset = target - search.obs['center'] + turn @ wrist
            options.append((cost, (left, right), dict(hand, offset=offset, quat=quat)))
    used = set()
    for _, tag, q in sorted(options, key=lambda item: item[0]):
        if tag in used or np.linalg.norm(q['offset']) > api.MAX_OFFSET_M:
            continue
        used.add(tag)
        yield q
        if len(used) == 3:
            break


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
    """沿原接触附近的表面移到更低或更对中的截面，按各指目标改变合拢路径。"""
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
    # 仅跟踪从物体向指腹一侧的交点，薄壁附近不要跳到背面。
    outward = np.array([-axis if f == 'thumb' else axis for f in fingers])
    steps = np.linspace(-0.008, 0.008, 17)
    target = points.copy()
    for scale in (0.5, 1.):
        trial = points + scale * delta
        rays = trial[:, None] + steps[None, :, None] * outward[:, None]
        field = search.surface.sdf(rays.reshape(-1, 3)).reshape(len(fingers), -1)
        d = field - 0.5 * kin.TOUCH_TOL_M
        for i, row in enumerate(d):
            ids = np.flatnonzero((row[:-1] <= 0.) & (row[1:] > 0.))
            if len(ids):
                j = ids[np.argmin(np.abs(steps[ids] + 0.0005))]
                u = -row[j] / (row[j + 1] - row[j])
                target[i] = rays[i, j] + u * (rays[i, j + 1] - rays[i, j])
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
    if r['table_while_closing'] and not r['never_touched']:
        q['offset'][2] += min(0.018, search.guard - r['gap_closing_m'])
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
    floor = float(np.clip(0.16 * search.height, 0.003, 0.008))
    r = search.check(base)
    if clear_contact(r) and r['gap_table_m'] > 0.009:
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
    ratio = search.height / max(widths.min(), 0.001)
    fs = 'pinch' if widths.min() < 0.045 or ratio < 0.6 else 'tripod'
    for tilt in (-60, -30, 0, 30):
        p = template_pose(obs, fs, yaw, tilt)
        p['offset'] += center - np.clip(0.4 * widths.min() - 0.01, 0.0, 0.03) * axis
        p.update(fixed_posture(fs))
        seed = search.entry(p, axis, floor)
        q = refine(search, seed, axis, floor)
        # 碰到物体不等于能抗重力。校正破坏可行性时保留同倾角的原姿态。
        if (clear_contact(search.check(seed)) and not np.isfinite(search.need(q))
                and np.isfinite(search.need(seed))):
            q = seed
        yield q


def pad_frame(search, opened, fingers, curl):
    """给定预期弯曲量，用指端内缘的中点和间距建立夹持坐标系。"""
    joints = opened.copy()
    for f in fingers:
        cols = list(FINGER_HAND_COLS[f])
        joints[cols] = np.minimum(opened[cols] + curl, HAND_UPPER[cols])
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


def fit_open_hand(search, xyz, axis):
    """沿夹持方向横移，比较整手在局部上缘和环境限制下的可达深度。"""
    depth = min(0.038, 0.6 * search.height)
    shift = np.arange(-8, 9) * (kin.POINT_SPACING_M / 2)
    ceiling = max(search.roof.max(), max(s[2] for s in search.supports) + 0.005)
    near = xyz[xyz[:, 2] < depth + ceiling]
    if not len(near):
        return 0., depth
    reach = np.array([min(depth, -search.lift(near + dx * axis, 0.005)) for dx in shift])
    i = np.argmax(reach - 0.4 * np.abs(shift))
    return shift[i], reach[i]


def spread_options(search, basis, target):
    """改变对掌角、食指侧摆和参与夹持的手指，先筛掉手掌受阻或末节够不到的姿态。"""
    widths = search.geom[2]
    top = target.copy()
    top[2] = search.top
    world = top + search.obs['center']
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
                    rot = basis @ api.axis_mat([1., 0., 0.], roll) @ frame
                    dx, depth = fit_open_hand(search, cloud @ rot.T + world, basis[:, 0])
                    offset = top + basis[:, 0] * dx - rot @ mid
                    offset[2] -= depth
                    q = dict(p, quat=np.roll(Rotation.from_matrix(rot).as_quat(), 1), offset=offset)
                    # 在估计的合拢时刻，偏向各指同时靠近侧壁、指端越过上沿的方案。
                    origin = offset + search.obs['center']
                    distances = [search.surface.sdf(tip @ rot.T + origin).min() for tip in tips]
                    cost = max(np.abs(distances)) + 0.5 * np.ptp(distances) - 0.45 * depth
                    options.append((cost, depth, q))
        # 浅抓时允许再调整张幅。
        for _, depth, q in sorted(options, key=lambda item: item[0])[:2]:
            desired = min(0.018, 0.4 * search.height)
            if depth < desired:
                q = dict(q, offset=q['offset'] - np.array([0., 0., desired - depth]))
                q = search.entry(q, basis[:, 0], 0.005)
            yield q
    yield from rim_options(search, basis, top)


def rim_options(search, basis, top):
    """宽物体再试偏转手掌和单侧预弯末节，比较两侧越过上沿后的合拢行程。"""
    height = search.height
    world = top + search.obs['center']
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
                    rot = basis @ api.axis_mat([1., 0., 0.], roll) @ frame
                    dx, depth = fit_open_hand(search, cloud @ rot.T + world, basis[:, 0])
                    origin = world + dx * basis[:, 0] - [0., 0., depth]
                    # 在真实横向位置比较张开、初触和再合拢，避免把空腔当作实心。
                    gaps = []
                    for path in paths:
                        xyz = path @ rot.T + origin
                        side = search.surface.sdf(xyz.reshape(-1, 3)).reshape(xyz.shape[:2])
                        above = xyz[:, :, 2] - world[2] + 2 * api.POINT_NOISE_M
                        gaps.append(np.maximum(side, above).min(1))
                    entry, contact, closed = np.array(gaps).T
                    cost = (max(0., kin.TOUCH_TOL_M - entry.min()) + np.abs(contact).max()
                            + max(0., closed.max() + api.POINT_NOISE_M) - 0.35 * depth)
                    if best is None or cost < best[0]:
                        best = cost, rot, dx, depth
                cost, rot, dx, depth = best
                offset = top + dx * basis[:, 0] - rot @ mid
                offset[2] -= max(depth, min(0.015, 0.4 * height))
                q = dict(p, quat=np.roll(Rotation.from_matrix(rot).as_quat(), 1), offset=offset)
                options.append((cost, q))
    for _, q in sorted(options, key=lambda item: item[0])[:3]:
        yield search.entry(q, basis[:, 0], 0.005)


def wide_options(search):
    """宽物体跨不过去时，保留三指末端平面对齐的候选，并扩展对掌姿态。"""
    obs = search.obs
    pts, _, widths, _, _ = search.geom
    if widths.min() <= 0.08:
        return
    yaw = 2. * np.argmin(widths)
    basis = api.yaw_mat(yaw)
    axis = basis[:, 0]
    # 用两侧支撑面定位，长向对准体心。末端只需越过上缘，不必伸到物体半高。
    target = search.com - obs['center']
    target += (bounds(pts @ axis).mean() - target @ axis) * axis
    target[2] = search.top - min(0.025, 0.4 * search.height)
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


def surface_pairs(search, *, inclined=False):
    """先查等高截面。无解时沿斜向切线查找高度不同的内外壁或上下缘。"""
    pts, _, widths, _, _ = search.geom
    rel = pts + search.obs['center'] - search.com
    if inclined:
        directions = [(yaw, tilt) for yaw in (0., 45., 90., 135.)
                      for tilt in (-48., -22., 22., 48.)]
    else:
        directions = [(yaw, 0.) for yaw in (0., 25., -25., 50., -50., 90.)]
    pairs = []
    for angle, tilt in directions:
        basis = api.yaw_mat(2. * np.argmin(widths) + angle)
        if inclined:
            basis = basis @ api.axis_mat([0., 1., 0.], tilt)
        axis, side = basis[:, 0], basis[:, 1]
        lo, hi = bounds(rel @ basis)
        x = np.arange(lo[0] - 0.012, hi[0] + 0.012, 0.0015)
        if inclined:
            # 在旋转后的坐标系铺满射线，确保远离中心的上沿也被采样。
            levels = lo[2] + (hi[2] - lo[2]) * np.linspace(0.04, 0.96, 13)
            lateral = np.array([0.4, 0.75])
        else:
            levels = lo[2] + (hi[2] - lo[2]) * np.array([0.35, 0.5, 0.68, 0.83])
            lateral = np.array([0.25, 0.55, 0.8])
        offsets = np.r_[0., lo[1] * lateral, hi[1] * lateral]
        origins = search.com + np.repeat(offsets, len(levels))[:, None] * side
        origins += np.tile(levels, len(offsets))[:, None] * basis[:, 2]
        rays = origins[:, None] + x[None, :, None] * axis
        d = search.surface.sdf(rays.reshape(-1, 3)).reshape(len(origins), -1)
        for origin, row in zip(origins, d):
            crossings = np.diff((row <= 0.5 * api.POINT_NOISE_M).astype(int), prepend=0, append=0)
            left, right = np.flatnonzero(crossings > 0), np.flatnonzero(crossings < 0) - 1
            segments = list(zip(left, right))
            if len(segments) > 1:
                segments.append((left[0], right[-1]))
            for i, j in segments:
                span = x[j] - x[i]
                if i and j < len(x) - 1 and 0.003 <= span <= 0.15:
                    pairs.append((origin + 0.5 * (x[i] + x[j]) * axis, axis, span))
    if not pairs:
        return

    # 在两侧的容差带上平滑估计法向，并检查外侧有没有容纳指腹的空间。
    mid, axes, spans = map(np.asarray, zip(*pairs))
    outward = np.stack([-axes, axes], axis=1)
    ends = mid[:, None] + (0.5 * spans[:, None, None] + 0.001) * outward
    field = search.surface.sdf
    delta = 0.002 * np.eye(3)
    probes = ends[:, :, None] + np.vstack([delta, -delta])
    values = field(probes.reshape(-1, 3)).reshape(len(pairs), 2, 6)
    normals = values[:, :, :3] - values[:, :, 3:]
    normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 0.001)
    facing = (normals * outward).sum(2).min(1)
    opposed = -(normals[:, 0] * normals[:, 1]).sum(1)
    outside = (ends + 0.010 * outward).reshape(-1, 3)
    room = np.minimum(field(outside), search.surface.env.gap(outside)).reshape(-1, 2).min(1)
    roof = search.heights(outside[:, :2]).reshape(-1, 2)
    obstruction = (roof - outside[:, 2].reshape(-1, 2)).max(1)
    diff = mid - search.com
    lever = np.abs(diff[:, 0] * axes[:, 1] - diff[:, 1] * axes[:, 0])
    if inclined:
        lever /= np.linalg.norm(axes[:, :2], axis=1)
    # 优先减小横向力臂；轴向偏心允许局部夹壁。上肩和进手遮挡计入代价。
    cost = (lever + 0.22 * np.abs((diff * axes).sum(1)) + 0.15 * abs(diff[:, 2])
            + 0.015 * (1 - facing) + 0.010 * (1 - opposed)
            + 0.012 * np.maximum(0., normals[:, :, 2].max(1))
            + 0.5 * np.clip(obstruction, 0., 0.035)
            + 0.7 * np.maximum(0., spans - 0.095))
    selected = []
    for k in np.argsort(cost, kind='stable'):
        if facing[k] < 0.35 or opposed[k] < 0. or room[k] < kin.TOUCH_TOL_M:
            continue
        if any(abs(axes[k] @ axes[j]) > 0.94 and abs(spans[k] - spans[j]) < 0.010
               and np.linalg.norm(mid[k] - mid[j]) < 0.014 for j in selected):
            continue
        selected.append(k)
        yield cost[k], mid[k], axes[k], spans[k]
        if len(selected) >= (8 if inclined else 5):
            break


def local_options(search, *, inclined=False):
    """把局部截面的两端配到合拢中的指腹，腕位随截面移动。"""
    pairs = list(surface_pairs(search, inclined=inclined))
    if not pairs:
        return
    options = []
    styles = [('pinch', False, None), ('pinch', True, None), ('tripod', False, None)]
    # 小间距时指端可能错身而过，改变食指侧摆再求合拢曲线。
    if any(span < 0.025 for _, _, _, span in pairs):
        styles.extend([('pinch', False, HAND_LOWER[3]), ('pinch', False, HAND_UPPER[3])])
    for fs, wide, splay in styles:
        hand = posture(fs, 1.) if wide else fixed_posture(fs)
        fingers = api.FINGER_SETS[fs]['fingers']
        cols = np.array([FINGER_HAND_COLS[f] for f in fingers]).ravel()
        opened, closed = hand['hand_open'], hand['hand_close']
        if wide:
            opened[1] = HAND_LOWER[1]
            opened[0] = 1.35
            opened[6:] = closed[6:] = 0.
        if splay is not None:
            opened[3] = splay
        closed[[0, 3]] = opened[[0, 3]]
        # 张幅较大时指间距可能先增后减。只在相邻的递减段插值，预留贴合行程。
        travel = closed[cols] - opened[cols]
        limit = min(1.05, travel.min() - 0.06)
        if inclined:
            # 一关节到限后另一关节仍可弯曲。实际张手位置从该曲线回退得到。
            limit = min(1.5, travel.max() - 0.06)
        if limit <= 0.08:
            continue
        curve = []
        for t in np.linspace(0., limit, 22 if inclined else 14):
            stage = pad_frame(search, opened, fingers, t)
            curve.append((t, stage[2] if stage is not None else np.nan))
        for k, (cost, mid, axis, span) in enumerate(pairs):
            if splay is not None and span >= 0.025:
                continue
            width = span + kin.TOUCH_TOL_M
            curl = next((a + (b-a) * (u-width) / (u-v)
                         for (a, u), (b, v) in zip(curve, curve[1:]) if u >= width >= v and u > v), None)
            if curl is None or curl < 0.06:
                continue
            pose = pad_frame(search, opened, fingers, curl)
            followup = pad_frame(search, opened, fingers, curl + 0.06)
            if pose is None or followup is None or followup[2] >= pose[2]:
                continue
            frame, pivot, _, frames = pose
            # 局部夹壁时限制张开距离，避免内侧指跨过空腔撞上远壁。
            entries = []
            for lead in ((0.15, 0.34) if inclined else (0.24,)):
                start = opened.copy()
                start[cols] = np.minimum(closed[cols], opened[cols] + max(0., curl - lead))
                p = dict(finger_set=fs, hand_open=start, hand_close=closed)
                entries.append((p, search.open_points(p) - pivot))
                if curl <= lead:
                    break
            after = followup[3]
            paths = []
            for f in fingers:
                paths.append(np.stack([search.tips[f] @ t[:3, :3].T + t[:3, 3] - pivot
                                       for t in (frames[f], after[f])]))
            best = None
            for direction in (axis, -axis):
                side = np.array([-direction[1], direction[0], 0.])
                side /= np.linalg.norm(side)
                basis = np.stack([direction, side, np.cross(direction, side)], axis=1)
                for roll in (0., -35., 35., -55., 55.):
                    rot = basis @ api.axis_mat([1., 0., 0.], roll) @ frame
                    dz, p = search.fit_entry(entries, rot, mid, allow_side=inclined)
                    if dz > 0.014:
                        continue
                    center = mid + [0., 0., dz]
                    offset = center - rot @ pivot - search.obs['center']
                    if np.linalg.norm(offset) > api.MAX_OFFSET_M:
                        continue
                    # 同时检查预测初触位置和后续小段行程。对侧指够不到时不应只靠单指得分。
                    gaps = []
                    for path in paths:
                        xyz = path.reshape(-1, 3) @ rot.T + center
                        gaps.append(search.surface.sdf(xyz).reshape(2, -1).min(1))
                    contact, follow = np.array(gaps).T
                    error = (abs(contact - kin.TOUCH_TOL_M).max() + np.ptp(contact)
                             + 1.5 * max(0., follow.max()) + 0.5 * dz)
                    if best is None or error < best[0]:
                        quat = np.roll(Rotation.from_matrix(rot).as_quat(), 1)
                        best = error, dict(p, offset=offset, quat=quat)
            if best is not None:
                options.append((best[0] + 0.35 * cost, k, best[1]))
    # 优先保留不同截面，预筛之后仍需通过完整的进手、合拢和静力检查。
    used = set()
    for _, k, p in sorted(options, key=lambda item: item[0]):
        tag = k, p['finger_set']
        if tag in used:
            continue
        used.add(tag)
        yield p
        if len(used) == (8 if inclined else 5):
            break


def alignment(touch):
    """各指内法向沿两侧接触连线的最小分量，排查同侧擦边。"""
    axis = contact_center(touch) - touch['thumb']['point']
    axis /= max(np.linalg.norm(axis), 1.e-8)
    return min((1 if f == 'thumb' else -1) * (axis @ t['normal_in']) for f, t in touch.items())


def nominal_force(search, r):
    if not clear_contact(r):
        return float('inf')
    # 分指同步常只改变初触时刻。若触点与法向相同，复用静力解，间隙仍逐姿态计算。
    key = tuple(sorted((f, tuple(v['point']), tuple(v['normal_in'])) for f, v in r['touch'].items()))
    if key not in search.balances:
        search.balances[key] = grasp_need.grasp_need(r['touch'], search.com)
    need = search.balances[key]
    if not np.isfinite(need):
        return float('inf')
    need *= 1. + max(0., 0.005-r['gap_table_m'])/0.004
    need *= 1. + max(0., kin.TOUCH_TOL_M + 2 * api.POINT_NOISE_M - r['gap_object_m']) / 0.006
    need *= 1. + max(0., search.guard-r['gap_closing_m'])/0.004
    need *= 1. + max(0., 0.65 - alignment(r['touch'])) + 0.5 * max(0., 0.5 - r['opposition'])
    # 其他指或近节比施力指更早接触，可能在合拢前就推动物体。
    if r['other_bodies_first']:
        lead = max(t['tick'] for t in r['touch'].values()) - min(r['other_bodies_first'].values())
        need *= 1. + min(0.8, lead / kin.CONTROL_HZ)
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
        # 原地拉开和短程跟进后的缺口只取较大者，避免重复惩罚同一次滑脱。
        residual = search.contact_patches(p)[2].max() - api.POINT_NOISE_M
        loss = max(max(release.values()), min(0.006, residual))
        need *= 1. + loss / (kin.TOUCH_TOL_M + api.POINT_NOISE_M)
    offset = np.linalg.norm((contact_center(r['touch']) - search.com)[:2])
    need *= 1. + lag / kin.CONTROL_HZ + offset / 0.02
    return float(need*np.exp(np.dot(CALIBRATION, contact_uncertainty(r, p, reference))))


def weak_contact(search, p):
    if not np.isfinite(search.need(p)):
        return True
    r = search.check(p)
    times, _, misses, release = search.closure(p)
    return (alignment(r['touch']) < 0.65 or r['opposition'] < 0.5
            or max(misses.values()) > api.POINT_NOISE_M or max(release.values()) > api.POINT_NOISE_M
            or search.contact_patches(p)[2].max() > 2 * api.POINT_NOISE_M
            or max(times.values()) - min(times.values()) > 30
            or r['gap_closing_m'] < 0. or bool(r['other_bodies_first']))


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
    preferred = min(plans.values(), key=lambda p: required_force(search, p, reference))
    if weak_contact(search, preferred):
        for p in local_options(search):
            add(p)
    if not np.isfinite(search.need(preferred)):
        for p in wide_options(search):
            add(p)
        # 合拢被环境挡住时先修正腕位；静力不平衡时再试局部换点。
        if not any(np.isfinite(search.need(p)) for p in plans.values()):
            clear = [p for p in plans.values() if search.check(p)['predicted'] == 'ok'
                     and not search.check(p)['descend_touch_bodies']]
            for seed in sorted(clear, key=lambda p: -grasp_score(search.check(p)))[:2]:
                if search.check(seed)['table_while_closing'] or search.check(seed)['other_bodies_first']:
                    for p in closing_options(search, seed):
                        add(p)
                for p in patch_options(search, seed):
                    add(p)
        if not any(np.isfinite(search.need(p)) for p in plans.values()):
            for p in local_options(search, inclined=True):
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
        supported = min(plans.values(), key=lambda p: required_force(search, p, reference))
        for p in support_options(search, supported):
            add(p)
        adjusted = min(plans.values(), key=lambda p: required_force(search, p, reference))
        if adjusted is not supported:
            add(retime(search, adjusted, extend=True))
    # 稳定排序，平分保留原先后次序，全无解仍由首个基础姿态兜底。
    scored = [(p, required_force(search, p, reference)) for p in plans.values()]
    return sorted(scored, key=lambda item: item[1])[:8]


def plan(obs):
    return min(candidates(obs), key=lambda item: item[1])[0]


def retry(obs, report):
    return None
