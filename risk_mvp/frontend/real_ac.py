"""Direct AC grasp from a localized world mesh or depth_obs observation. No simulation."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from tempfile import TemporaryFile
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from risk_mvp.frontend import real_exec as R
from risk_mvp.frontend.xhand_units import closure_threshold_N

BASE = np.array([0., 0., .2])  # scene world -> base_link origin, metres
HOME = np.deg2rad([0., -89.95, 89.96, -89.96, -89.95, -44.98])


MANUAL_STEP_RAD = .04
HAND_HZ = 50
RISK_SPEED = .08  # rad/s before contact
RISK_CREEP = .02
SDK_STEP_N = .1
CUP_TOLERANCE_N = .5
FINGER_JOINTS = {'thumb': slice(0, 3), 'index': slice(3, 6), 'middle': slice(6, 8)}


def zero_tactile_on_start(robot, poll):
    """Use XHand board IDs from the LeRobot periodic tactile reset recorder."""
    hand = robot.hand
    if hand._device is None:
        raise RuntimeError('XHand SDK 未连接，无法清零触觉')
    print('启动时空载清零五指触觉，请保持指尖无接触', flush=True)
    errors = []
    for sensor_id in range(0x11, 0x16):
        poll()
        result = hand._device.reset_sensor(hand._hand_id, sensor_id)
        if int(result.error_code) != 0:
            errors.append(f'{sensor_id:#04x} ({result.error_code}) {result.error_message}')
    if errors:
        raise RuntimeError('XHand 触觉清零失败 ' + ', '.join(errors))
    print('XHand 五指触觉清零指令均已成功返回', flush=True)


def check_risk_targets(plan):
    if not plan.get('risk'):
        return
    targets = plan['forces']
    if set(targets) != set(FINGER_JOINTS) or any(
            not np.isfinite(v) or v < SDK_STEP_N for v in targets.values()):
        raise SystemExit(f'预测合力 {targets} 无法用当前 0.1 N 步长可靠跟踪，取消抓取，不上调目标。')


def risk_step(h, limit, targets, readings, period, *, creep=False, tolerance=0., independent=False):
    """Hold fingers that have reached their targets while the others continue at creep speed."""
    if any(not np.isfinite(readings[k]) or (not independent and readings[k] > goal+tolerance+1e-9)
           for k, goal in targets.items()):
        return 'overload', h
    # A wide band must never qualify zero force as contact.
    held = {k for k, goal in targets.items()
            if readings[k]+1e-9 >= (max(SDK_STEP_N, goal-tolerance) if tolerance else goal-SDK_STEP_N/2)}
    if len(held) == len(targets):
        return 'settle', h
    speed = RISK_CREEP if creep or any(readings.values()) else RISK_SPEED
    step = speed*period
    delta = np.clip(limit-h, -step, step)
    for finger in held:
        delta[FINGER_JOINTS[finger]] = 0.
    if not np.any(delta):
        return 'travel_limit', h
    return 'advance', h+delta


def plan(source, force_scale=None, risk_args=None, *, pose_only=False):
    if pose_only and (force_scale is not None or risk_args is not None):
        raise ValueError('Position-only control cannot use force targets')
    from risk_mvp.frontend import api, kin
    from risk_mvp.frontend.policies import agent_AC
    if source.suffix == '.npz':
        with np.load(source, allow_pickle=False) as z:
            obs = dict(center=z['center'], points=z['points'], height=float(z['height']), attempt=0)
    elif source.suffix == '.obj':
        import trimesh
        from risk_mvp.frontend.depth_obs import obs_from_points
        obs = obs_from_points(trimesh.load(source, force='mesh').vertices, BASE[2])
    else:
        raise ValueError('Expected depth_obs obs.npz or a localized world-frame mesh (.obj)')
    p, err = api.validate(agent_AC.plan(obs), enforce_force_limits=False)
    if err:
        raise ValueError(err)
    thresholds = {}
    risk = None
    if risk_args is not None:
        from risk_mvp.frontend.real_risk import allocate
        thresholds, risk = allocate(risk_args, obs, p)
    elif force_scale is not None:
        for finger, target in p['forces'].items():
            scaled = target * force_scale
            if not np.isfinite(scaled) or scaled < 0:
                raise ValueError(f'{finger}: invalid scaled force {scaled:g} N')
            thresholds[finger] = closure_threshold_N(scaled)
    opened, closed, _ = kin.hand_fields(p)
    contact_pose = None
    if pose_only or risk is not None:
        check = kin.check(obs, p, return_contact_pose=True)
        if check['predicted'] != 'ok' or check['table_while_closing']:
            raise ValueError(f"无法确定接触姿态，预测结果 {check['predicted']}，闭合碰桌 {check['table_while_closing']}")
        contact_pose = check['contact_pose']
        if pose_only:
            closed = contact_pose
    return dict(center=obs['center'], wrist=obs['center']+p['offset']-BASE, quat=p['quat'],
                approach=p['approach'], opened=opened, closed=closed, contact_pose=contact_pose, forces=thresholds, risk=risk,
                pose_only=pose_only)


class Arm:
    """URDF chain from base_link to the pose AC specifies, including the XHand adapter."""
    def __init__(self, link='right_hand_link'):
        xml = ET.parse(ROOT/'ur7e_xhand_sim/generated/ur7e_xhand.urdf')
        joints = {j.find('child').get('link'): j for j in xml.findall('joint')}
        chain = []
        while link != 'base_link':
            j = joints[link]
            chain.append(j)
            link = j.find('parent').get('link')
        self.chain = []
        limits = []
        for j in reversed(chain):
            origin = j.find('origin')
            T = np.eye(4)
            T[:3, 3] = np.fromstring(origin.get('xyz'), sep=' ')
            T[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
            axis = None
            if j.get('type') != 'fixed':
                if j.get('name') != R.ARM_JOINTS[len(limits)]:
                    raise ValueError('Unexpected UR7e joint order')
                axis = np.fromstring(j.find('axis').get('xyz'), sep=' ')
                limits.append([float(j.find('limit').get(k)) for k in ('lower', 'upper')])
            self.chain.append((T, axis))
        self.bounds = np.array(limits).T

    def fk(self, q):
        T = np.eye(4)
        angles = iter(q)
        for origin, axis in self.chain:
            T = T @ origin
            if axis is not None:
                T[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(axis*next(angles)).as_matrix()
        return T

    def ik(self, pos, rot, seed):
        def residual(q):
            T = self.fk(q)
            return np.r_[T[:3, 3]-pos, Rotation.from_matrix(rot.T @ T[:3, :3]).as_rotvec()]
        sol = least_squares(residual, seed, bounds=self.bounds)
        if np.linalg.norm(sol.fun) > .0005:
            raise ValueError(f'Unreachable AC wrist pose {pos}, IK residual {sol.fun}')
        return sol.x

    def path(self, p, start):
        rot = Rotation.from_quat(np.roll(p['quat'], -1)).as_matrix()
        target = np.array(p['wrist'])
        pre = target + p['approach']
        q = self.ik(pre, rot, start)
        down = [q]
        for point in np.linspace(pre, target, 31)[1:]:
            down.append(self.ik(point, rot, down[-1]))
        return np.array(down)


def execute(robot, poll, p, hz, recorder=None, *, hand_hz=HAND_HZ, summary=None):
    if not hz <= hand_hz <= HAND_HZ:
        raise ValueError('Expected arm rate <= hand rate <= 50 Hz')
    print(f'目标频率 UR7e {hz} Hz，触觉采样与阈值闭合 {hand_hz} Hz', flush=True)
    def phase(name):
        if summary is not None:
            summary["stage"] = name
        if recorder is not None:
            recorder.phase = name

    check_risk_targets(p)
    risk = p.get('risk')
    tare = None
    peaks = dict.fromkeys(p['forces'], 0.)

    checking = False
    valid_read = True

    def observe():
        nonlocal valid_read
        if checking:
            from risk_mvp.frontend.xhand_diagnostics import read_observation
            if recorder is None:
                obs, trace = read_observation(robot)
            else:
                obs = recorder.observe(robot)
                trace = recorder.rows[-1][3]
            valid_read = (trace['read_count'] == 1 and trace['error_code'] == 0
                          and not trace['trace_error'] and not trace['hand_fallback']
                          and not trace['composite_fallback'] and not trace['board'][:, 2:].any()
                          and np.isfinite(trace['sdk']).all())
        else:
            obs = recorder.observe(robot) if recorder is not None else robot.get_observation()
        if risk and tare is not None:
            for f, value in fingertip_forces(obs).items():
                peaks[f] = max(peaks[f], value)
        return obs

    def wait_with_observations(seconds=None):
        if recorder is None and not risk:
            return poll(confirm=True) if seconds is None else poll(seconds)
        end = None if seconds is None else time.monotonic()+seconds
        while end is None or time.monotonic() < end:
            if poll(watch_enter=end is None):
                return
            start = time.monotonic()
            observe()
            deadline = start+1/hand_hz if end is None else min(end, start+1/hand_hz)
            if poll(max(0., deadline-time.monotonic()), watch_enter=end is None):
                return


    targets = p['forces']
    sensors = {f: R.SENSOR[f] for f in targets}

    def fingertip_forces(obs):
        values = R.forces_of(obs, sensors, tare=tare)
        if not np.isfinite(list(values.values())).all():
            raise ValueError('Invalid fingertip feedback')
        return values

    def sense():
        poll()
        obs = observe()
        poll()
        q = R.joints_of(obs)
        if not np.isfinite(q).all():
            raise ValueError('Invalid robot feedback')
        return q, obs

    def send_hand(hand, *, closing=False):
        if hand.shape != (12,) or not np.isfinite(hand).all():
            raise ValueError('Expected 12 finite hand joint targets')
        if poll(watch_enter=closing):
            return False
        robot.hand.send_action({f'joint_{i}.pos': float(v) for i, v in enumerate(hand)})
        return True

    def send(q):
        # AC supplies joints only. The composite send_action also requires
        # teleoperation landmarks after dispatch. Use the same driver order
        # directly, with stop/disconnect handled by main's finally block.
        if q.shape != (18,) or not np.isfinite(q).all():
            raise ValueError('Expected 6 arm and 12 hand joint targets')
        arm_action = {f'joint_{i}.pos': float(v) for i, v in enumerate(q[:6])}
        poll()
        robot.arm.send_action(arm_action)
        send_hand(q[6:])

    q, initial = sense()
    if targets:
        fingertip_forces(initial)
    arm = Arm()
    down = arm.path(p, q[:6])
    # Raise at most 50 mm along the approach axis, then return to the pickup pose.
    travel = np.linalg.norm(p['approach'])
    steps = min(len(down)-1, max(1, int(.05*(len(down)-1)/max(travel, 1e-6))))
    up = down[::-1][:steps+1]
    opened, closed = np.array(p['opened']), np.array(p['closed'])
    # Uninstrumented ring and little fingers must not follow a blind full wrap.
    opened[8:] = 0.
    closed[8:] = 0.

    # Distribute 50 observations across 15 arm periods (3, 3, 4, ...).
    # Never replay missed samples or send extra servoJ commands.
    remainder = 0

    def move(goal):
        nonlocal q, remainder
        for t in R.ramp(q, goal, hz, arm_rad_s=.30):
            start = time.monotonic()
            sense()
            send(t)
            count, remainder = divmod(remainder+hand_hz, hz)
            if recorder is not None or risk:
                for i in range(1, count):
                    delay = start+i/(count*hz)-time.monotonic()
                    if delay > 0:
                        poll(delay)
                        observe()
            poll(max(0., start+1/hz-time.monotonic()))
            q = t

    phase('approach')
    print('approach', flush=True)
    move(np.r_[down[0], opened])
    phase('descend')
    print('descend', flush=True)
    for joints in down[1:]:
        move(np.r_[joints, opened])
    phase('close')
    h = opened.copy()
    automatic = False
    manual_lift = False
    if p.get('pose_only'):
        print('纯位置闭合，目标为 AC 预测接触姿态，触觉不参与控制。', flush=True)
        move(np.r_[down[-1], closed])
        h = closed.copy()
    elif not targets:
        poll()
        print('手动闭合，无触觉阈值。C 点动一步，Enter 结束闭合，Q 停止。', flush=True)
        while True:
            key = poll(1/hand_hz, watch_enter=True, watch_close=True)
            if key is True:
                break
            if key == 'close':
                goal = h + np.clip(closed-h, -MANUAL_STEP_RAD, MANUAL_STEP_RAD)
                move(np.r_[down[-1], goal])
                h = goal
                if np.allclose(h, closed):
                    print('已到达计划闭合位置。', flush=True)
                    break
            elif recorder is not None:
                observe()
    else:
        checking = bool(risk)
        _, obs = sense()
        if checking and (not valid_read or any(fingertip_forces(obs).values())):
            if summary is not None:
                summary['reason'] = 'preload' if valid_read else 'invalid_feedback'
            print('闭合前反馈异常或已有载荷，取消闭合，不对带载手指去皮。', flush=True)
            return False
        tare = R.force_vectors_of(obs, sensors)
        if not np.isfinite(list(tare.values())).all():
            raise ValueError('Invalid XYZ force baseline')
        if risk:
            tolerance = CUP_TOLERANCE_N if risk.get('target_source') == 'cupcake_box_fixed' else 0.
            independent = risk.get('independent_stop', False)
            if independent:
                print('苹果逐指闭合，单指超过目标仅保持该指，三指连续达标 10 帧后抬升', flush=True)
            if tolerance:
                print(f'纸杯闭合容差 ±{tolerance} N，每指至少 {SDK_STEP_N} N 才算接触', flush=True)
            print('目标合力 (N)', targets, '逐指达标停指，其余指继续慢速闭合，Enter 取消并松开，Q 中止指令', flush=True)
            start = time.monotonic()
            stable = 0
            paused = False
            steps = 0
            period = 1/hand_hz
            waypoint = None
            if p.get('contact_pose') is not None:
                waypoint = np.array(p['contact_pose'], dtype=float)
                waypoint[8:] = 0.
            creep = False
            overload_choice = False
            while True:
                tick_start = time.monotonic()
                if not overload_choice and poll(watch_enter=True):
                    reason = 'cancelled'
                    break
                forces = fingertip_forces(observe())
                steps += 1
                if not valid_read:
                    reason = 'invalid_feedback'
                    break
                # The geometric first contact is a speed transition, not a stop.
                creep = creep or any(forces.values())
                goal_pose = closed if waypoint is None else waypoint
                state, goal = risk_step(h, goal_pose, targets, forces, period, creep=creep, tolerance=tolerance, independent=independent)
                # Held fingers may never reach their geometric waypoint.
                if waypoint is not None and state == 'travel_limit':
                    waypoint = None
                    creep = True
                    print('未达标手指继续低速闭合至触觉达标或 AC 原始目标角', flush=True)
                    state, goal = risk_step(h, closed, targets, forces, period, creep=True, tolerance=tolerance, independent=independent)
                if state == 'overload' and not overload_choice:
                    overload_choice = True
                    paused = True
                    print('超力，保持位置。目视抓稳后 L 抬起并放回，Enter 松开，C 重新检查，Q 中止', forces, flush=True)
                if state == 'travel_limit' and not paused:
                    print('暂停闭合，保持当前目标。C 重新检查，Enter 松开，Q 中止', state, flush=True)
                    paused = True
                if paused:
                    stable = 0
                    key = poll(max(0., tick_start+period-time.monotonic()),
                               watch_enter=True, watch_close=True, watch_lift=overload_choice)
                    if key == 'lift' and overload_choice:
                        # Recheck after the operator's decision. Never queue a lift.
                        forces = fingertip_forces(observe())
                        if not valid_read:
                            reason = 'invalid_feedback'
                            break
                        # L is the operator's visual confirmation, independent of contact counts.
                        manual_lift = True
                        break
                    elif key == 'close':
                        paused = overload_choice = False
                    elif key:
                        reason = 'cancelled'
                        break
                    continue
                if state == 'advance':
                    stable = 0
                    if not send_hand(goal, closing=True):
                        reason = 'cancelled'
                        break
                    h = goal
                elif state == 'settle':
                    stable += 1
                    if stable >= 10:
                        automatic = True
                        break
                else:
                    reason = state
                    break
                if poll(max(0., tick_start+period-time.monotonic()), watch_enter=True):
                    reason = 'cancelled'
                    break
            checking = False
            elapsed = time.monotonic()-start
            rate = (steps-1)/elapsed if elapsed > 0 and steps else 0.
            print(f'闭合采样 {steps} 帧，约 {rate:.1f} Hz，去皮后三轴合力 (N)', forces if steps else {}, flush=True)
            if not automatic and not manual_lift:
                if summary is not None:
                    summary['reason'] = reason
                print('停止闭合，原位退回张手姿态，不抬升', reason, flush=True)
                phase('release')
                # Only reverse hand travel while still at the table.
                for target in R.ramp(np.r_[down[-1], h], np.r_[down[-1], opened], hand_hz,
                                     hand_rad_s=R.CLOSE_RAD_S):
                    poll()
                    send_hand(target[6:])
                    poll(period)
                path = Path(risk['directory'])/'feedback.json'
                path.write_text(json.dumps(dict(peak_delta_norm_N=peaks, automatic=False,
                    force_metric='norm_of_xyz_delta', target_norm_N=targets,
                    aborted=reason, damage=None), indent=2))
                return False
        else:
            print('三轴合力阈值 (N)', targets, '全部达标自动抬起，Enter 暂停闭合，Q 停止。', flush=True)
            finger_joints = FINGER_JOINTS
            stopped = set()
            forces = dict.fromkeys(targets, 0.)
            period = 1/hand_hz
            end = time.monotonic()+6.
            samples = []
            for tick in range(6*hand_hz+1):
                if poll(watch_enter=True):
                    break
                start = time.monotonic()
                samples.append(start)
                forces = fingertip_forces(observe())
                if poll(watch_enter=True):
                    break
                contact = {f for f in targets if forces[f] >= targets[f]}
                # Freeze individual fingers on first contact. Only simultaneous
                # contact qualifies for automatic lift, not accumulated past peaks.
                stopped.update(contact)
                if contact == set(targets):
                    automatic = True
                    break
                if tick == 6*hand_hz or time.monotonic() >= end:
                    break
                delta = np.clip(closed-h, -R.CLOSE_RAD_S*period, R.CLOSE_RAD_S*period)
                for f in stopped:
                    delta[finger_joints[f]] = 0.
                if not np.any(delta):
                    break
                # Arm is stationary at the approach endpoint, as during hold.
                if not send_hand(h+delta, closing=True):
                    break
                h += delta
                if poll(max(0., start+period-time.monotonic()), watch_enter=True):
                    break
            if len(samples) > 1 and samples[-1] > samples[0]:
                print(f'闭合循环实测 {(len(samples)-1)/(samples[-1]-samples[0]):.1f} Hz', flush=True)
            print('去皮后三轴合力 (N)', {f: round(v, 3) for f, v in forces.items()}, flush=True)
    q = np.r_[down[-1], h]
    if not automatic and not manual_lift:
        poll()
        print('闭合已暂停。目视确认抓稳后按 Enter 抬起，按 Q 停止。', flush=True)
        phase('confirm')
        wait_with_observations()
    phase('lift')
    print('lift', flush=True)
    for joints in up[1:]:
        move(np.r_[joints, h])
    phase('hold')
    wait_with_observations(R.HOLD_S)
    phase('place')
    print('place', flush=True)
    for joints in up[-2::-1]:
        move(np.r_[joints, h])
    phase('open')
    move(np.r_[down[-1], opened])
    if risk:
        tare = None
        path = Path(risk['directory'])/'feedback.json'
        path.write_text(json.dumps(dict(peak_delta_norm_N=peaks, automatic=automatic, manual_overload_lift=manual_lift,
                                        force_metric='norm_of_xyz_delta', target_norm_N=targets,
                                        damage=None), indent=2))
        print('去皮后三轴合力峰值 (N)', peaks, path, flush=True)
    phase('retreat')
    for joints in down[-2::-1]:
        move(np.r_[joints, opened])
    return True


def worker(cmd, poll, output=None):
    """Keep stop keys active during localization and policy inference."""
    with subprocess.Popen(cmd, cwd=ROOT, stdout=output) as child:
        try:
            while child.poll() is None:
                if poll is None:
                    child.wait()
                else:
                    poll(.1)
            if child.returncode:
                raise SystemExit(child.returncode)
        finally:
            if child.poll() is None:
                child.terminate()


def prepare(a, robot=None, poll=None):
    from risk_mvp.frontend.run_results import scan_workspace
    if a.source is None:
        with scan_workspace(a.run_dir, keep_mesh=a.asset is None) as work:
            p = prepare_plan(a, robot, poll, work)
        a.source = a.run_dir/'obs.npz'
        print('定位完成', a.source, flush=True)
        return p
    return prepare_plan(a, robot, poll, None)


def prepare_plan(a, robot, poll, run):
    if run is not None:
        a.summary['stage'] = 'localization'
        if a.auto_wrist:
            from risk_mvp.frontend.wrist_scan import scan
            scan(run, a, robot, Arm(), poll)
        elif a.wrist:
            from risk_mvp.frontend.wrist_views import capture
            capture(run/'raw', a.arm_ip, count=a.views)
        else:
            R.cmd_capture(argparse.Namespace(out=run/'capture', warmup=30))
        cmd = [ROOT/'.venv/bin/python', '-m', 'risk_mvp.frontend.locate_object', run,
               '--object', a.object, '--contact-views']
        if a.asset is not None:
            cmd.extend(['--asset', a.asset, '--segmentation', a.segmentation])
        if a.target_xy is not None:
            cmd.extend(['--target-xy', *map(str, a.target_xy)])
        if a.wrist or a.auto_wrist:
            cmd.append('--wrist')
        worker(cmd, poll)
        a.source = run/'obs.npz'
        if a.locate_only:
            print('定位完成', a.source)
            return
    a.summary['stage'] = 'planning'
    cmd = [ROOT/'.venv/bin/python', __file__, a.source.resolve(), '--policy-only', '--run-dir', a.run_dir]
    if a.pose_only:
        cmd.append('--pose-only')
    if a.force_scale is not None:
        cmd.extend(['--force-scale', str(a.force_scale)])
    if a.risk:
        if not a.censorbayes:
            print('风险规划采用 Astra 逐区域区间 + 删失贝叶斯更新，不加载训练网络。', flush=True)
        cmd.append('--risk')
        for name in ('astra_json', 'censorbayes', 'risk_group', 'risk_history', 'mass_kg', 'risk_mu', 'slip_reserve', 'risk_eps'):
            value = getattr(a, name)
            if value is not None:
                cmd.extend(['--'+name.replace('_', '-'), str(value)])
    if a.auto_wrist:
        with TemporaryFile(mode='w+') as log:
            worker(cmd, poll, log)
            log.seek(0)
            result = log.read()
        poll()
    else:
        result = subprocess.check_output(cmd, text=True)
    p = json.loads(result.splitlines()[-1])
    a.summary['plan'] = {k: v for k, v in p.items() if k not in ('risk', 'forces', 'pose_only')}
    if not p.get('risk'):
        a.summary['forces'] = p['forces']
    if a.live:
        check_risk_targets(p)
    if a.pose_only:
        if not p.get('pose_only') or p['forces'] or p.get('risk'):
            raise ValueError('Expected position-only AC plan')
        print('AC 预测接触关节角 (rad)', p['closed'], flush=True)
    print('agent_AC | center (world m)', p['center'], '| wrist (base m)', p['wrist'], flush=True)
    if p.get('risk'):
        print('Astra / 风险分力', p['risk'], '| 三轴合力目标 (N)', p['forces'], flush=True)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path, nargs='?')
    ap.add_argument('--relocalize', action='store_true', help='Use the two fixed RGB-D cameras')
    ap.add_argument('--views', type=int, choices=(2,3,4),
                    help='Auto wrist with asset defaults to 2 (wrist_1 and wrist_3)')
    ap.add_argument('--segmentation', choices=('depth', 'sam'),
                    help='Auto wrist with asset uses depth by default. Other modes default to SAM.')
    ap.add_argument('--asset', type=Path, help='Local mesh or asset directory to register against RGB-D')
    ap.add_argument('--object',
                    help='sponge uses the yellow 27 mm model. Any other label uses generic RGB-D geometry')
    ap.add_argument('--target-xy', type=float, nargs=2, metavar=('X', 'Y'),
                    help='Approximate target in project world metres for generic localization')
    ap.add_argument('--wrist', action='store_true', help='Locate with manual D405 views')
    ap.add_argument('--auto-wrist', action='store_true',
                    help='LIVE: home arm/hand and move through taught D405 poses')
    ap.add_argument('--locate-only', action='store_true', help='Exit after fitting, without grasping')
    ap.add_argument('--pose-only', action='store_true',
                    help='Close to predicted contact angles without force feedback, Enter to lift')
    ap.add_argument('--force-scale', type=float,
                    help='Enable automatic force-based closure instead of manual steps (scaled AC targets without clipping)')
    ap.add_argument('--risk', action='store_true',
                    help='Estimate per-contact force priors with Astra and allocate forces using --mass-kg')
    ap.add_argument('--astra-json', type=Path, help='Reuse numerical Astra estimates for these same contacts')
    ap.add_argument('--censorbayes', type=Path, help='Trusted local e2e train-cb ensemble')
    ap.add_argument('--risk-group', choices=('local', 'fragile', 'hard', 'deformable'))
    ap.add_argument('--risk-history', type=Path, help='Confirmed censor rows for these same contact patches')
    ap.add_argument('--mass-kg', type=float, help='Measured mass in kg (required with --risk)')
    ap.add_argument('--risk-mu', type=float, help='Estimated friction coefficient (default 0.5)')
    ap.add_argument('--slip-reserve', type=float,
                    help='Reserve a fraction of friction capacity in --risk planning (0.2 = 20%%, default 0)')
    ap.add_argument('--risk-eps', type=float, help='Optional damage budget. Omit to penalize risk without a hard cutoff')
    ap.add_argument('--save-tactile', action=argparse.BooleanOptionalAction, default=True,
                    help='Save touch, heatmaps and aligned front/left/wrist RGB videos')
    ap.add_argument('--live', action='store_true')
    ap.add_argument('--arm-ip', default='192.168.1.102')
    ap.add_argument('--run-dir', type=Path, help=argparse.SUPPRESS)
    ap.add_argument('--policy-only', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.pose_only and (a.risk or a.force_scale is not None or a.locate_only):
        ap.error('--pose-only cannot be combined with --risk, --force-scale or --locate-only')
    if not a.risk and any(x is not None for x in (a.astra_json, a.censorbayes, a.risk_group,
                                                     a.risk_history, a.mass_kg, a.risk_mu, a.slip_reserve, a.risk_eps)):
        ap.error('Risk options require --risk')
    if a.risk:
        if a.mass_kg is None:
            ap.error('--risk requires measured mass --mass-kg (kg)')
        if a.force_scale is not None or a.locate_only:
            ap.error('--risk cannot be combined with --force-scale or --locate-only')
        if bool(a.censorbayes) != bool(a.risk_group):
            ap.error('Supply --censorbayes and --risk-group together')
        for name in ('astra_json', 'censorbayes', 'risk_history'):
            path = getattr(a, name)
            if path is not None:
                if not path.is_file():
                    ap.error(f'Missing risk input: {path}')
                setattr(a, name, path.resolve())
        a.slip_reserve = 0. if a.slip_reserve is None else a.slip_reserve
        if not 0 <= a.slip_reserve < 1:
            ap.error('--slip-reserve must be in [0, 1), e.g. 0.2 for 20%')
        a.risk_mu = .5 if a.risk_mu is None else a.risk_mu
        if (a.risk_eps is not None and not 0 < a.risk_eps < 1) or not 0 < a.risk_mu < np.inf or (
                a.mass_kg is not None and not 0 < a.mass_kg < np.inf):
            ap.error('Require 0 < eps < 1 and positive finite friction and mass')
    if a.force_scale is not None and (not np.isfinite(a.force_scale) or a.force_scale <= 0):
        ap.error('--force-scale must be finite and positive')
    if a.asset is not None:
        if a.source is not None:
            ap.error('--asset requires camera capture and cannot be combined with a saved source')
        from risk_mvp.frontend.mesh_asset import resolve_asset, metric_scale
        try:
            a.asset = resolve_asset(a.asset)
            units = metric_scale(a.asset)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        print('配准资产', a.asset, '米/单位', units if units else '按深度估计', flush=True)
        if a.object is None:
            a.object = ''.join(c if c.isalnum() else '_' for c in a.asset.stem)[:64] or 'generic'
    if a.object is None:
        a.object = 'sponge'
    if not a.object or len(a.object) > 64 or not all(c.isalnum() or c in '_-' for c in a.object) or a.object.startswith('-'):
        ap.error('Use a short object label containing letters, numbers, underscores or hyphens')
    auto_asset = a.auto_wrist and a.asset is not None
    if a.views is None:
        a.views = 2 if auto_asset else 3
    if a.segmentation is None:
        a.segmentation = 'depth' if auto_asset else 'sam'
    if a.views != 3 and not (a.wrist or a.auto_wrist):
        ap.error('--views requires --wrist or --auto-wrist')
    if a.views == 2 and not a.asset:
        ap.error('--views 2 requires --asset')
    if a.segmentation == 'depth' and not a.asset:
        ap.error('--segmentation depth requires --asset')
    sponge = a.asset is None and a.object == 'sponge'
    if a.target_xy is not None and (sponge or a.source is not None or not np.isfinite(a.target_xy).all()):
        ap.error('--target-xy requires generic camera localization and two finite coordinates')
    if a.source is not None and a.object != 'sponge':
        ap.error('Use the saved obs.npz alone, without --object')
    if sum((a.relocalize, a.wrist, a.auto_wrist, a.source is not None)) != 1:
        ap.error('Supply --auto-wrist, --wrist, --relocalize or one localization file')
    if a.locate_only and a.source is not None:
        ap.error('--locate-only requires capture')
    if a.policy_only:
        result = plan(a.source, pose_only=True) if a.pose_only else plan(a.source, a.force_scale, a if a.risk else None)
        print(json.dumps(result, default=lambda x: x.tolist(), allow_nan=False))
        return
    if a.auto_wrist and not a.live:
        ap.error('--auto-wrist moves the robot and requires --live')
    a.hz, a.hand_hz, a.max_relative_target = 15, HAND_HZ, .08
    a.hand_protocol, a.hand_serial_port, a.hand_ethercat_interface = 'EtherCAT', '/dev/ttyUSB0', ''
    if a.live and (not a.locate_only or a.auto_wrist):
        R.require_root(a)
    from risk_mvp.frontend.run_results import results
    with results(ROOT/'runs', a) as (a.run_dir, a.summary):
        run_grasp(a)


def run_grasp(a):
    if not a.auto_wrist:
        p = prepare(a)
        if p is None:
            return
    if not a.live:
        a.summary['stage'] = 'offline_ik'
        down = Arm().path(p, HOME)
        print('Offline IK from home, pre-grasp and grasp (rad)', down[[0, -1]])
        return
    if a.wrist:
        if input('确认定位结果和运动空间，切换到远程控制后输入 GO 抓取：').strip() != 'GO':
            a.summary['stage'] = 'cancelled'
            return
    from risk_mvp.frontend.tactile_record import recording
    # Exit the terminal and robot contexts before compression or video encoding.
    try:
        a.summary['stage'] = 'connection'
        with recording(a.save_tactile, a.run_dir) as recorder, R.stop_keys() as poll, R.connected_robot(a, poll) as robot:
            a.summary['stage'] = 'tactile_zero'
            zero_tactile_on_start(robot, poll)
            if a.auto_wrist:
                p = prepare(a, robot, poll)
                if p is None:
                    return
            a.summary['stage'] = 'execution'
            if recorder is not None:
                recorder.start(p, poll)
            if not execute(robot, poll, p, a.hz, recorder, hand_hz=a.hand_hz, summary=a.summary):
                raise SystemExit(1)
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == '__main__':
    main()
