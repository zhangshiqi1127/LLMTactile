#!/usr/bin/env python3
"""Real UR7e + XHand: capture the scene cameras' depth, and execute a trajectory real_traj.py checked in simulation.

Runs on the robot machine (4060) in its LeRobot deployment environment (lerobot.robots.ur7e_xhand, as
ur7e_xhand_deploy_pi0_client: UR7e over RTDE servoj, XHand over EtherCAT; EtherCAT needs root: sudo -E python ...).
Imports only numpy, json and, per command, pyrealsense2 / lerobot; none of the simulation code.

  probe    connect, print the current joints (arm_joint_i.pos, hand_joint_i.pos), the fingertip forces and every
           observation key, disconnect. Nothing moves.
  capture  scene_front / scene_left RealSense depth aligned to colour (rs.align), 640 x 480 -> <out>/<cam>_depth.png
           (uint16), <cam>_color.png, capture.json (depth_scale, the colour intrinsics the stream reports). Input of
           depth_obs.py real. The robot must not be in the cameras' view of the table.
  run      a real_traj.py output (traj.npz + report.json with status 'ok'):
             0. move slowly from the current joints to the trajectory's first target (<= PREMOVE_RAD_S);
             1. approach, descend and the arm's correction before the close ('correct'): the simulation's targets,
                time stretched by --slow;
             2. close: the pressing fingers (thumb, index, middle) move from the hand's posture at the end of the
                descent toward the simulation's closed posture (and up to CLOSE_OVERSHOOT x further); each finger
                stops when its fingertip force (|calc_force|, tared at the start of the close) reaches its target
                (thumb 2 N, index / middle 1 N: the plan's own, the template default); the other hand joints
                and the arm follow the simulation's close targets;
             3. lift: the simulation's arm targets, the hand held where the close stopped;
             4. hold HOLD_S, then (unless --no-place) put the object back: lower again, open, retreat up.
           --dry-run: connect and read, print every phase, send nothing. --step: ENTER before each phase.
           Every tick is logged to <out>/exec_log.npz (sent action, measured joints, fingertip forces).

  sudo -E python risk_mvp/frontend/real_exec.py probe
  python risk_mvp/frontend/real_exec.py capture --out runs/tennis_01/capture
  sudo -E python risk_mvp/frontend/real_exec.py run --traj runs/tennis_01/traj --dry-run
  sudo -E python risk_mvp/frontend/real_exec.py run --traj runs/tennis_01/traj --slow 3 --step
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SIM_HZ = 60
ARM_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint',
              'wrist_3_joint']
HAND_JOINTS = ['right_hand_thumb_bend_joint', 'right_hand_thumb_rota_joint1', 'right_hand_thumb_rota_joint2',
               'right_hand_index_bend_joint', 'right_hand_index_joint1', 'right_hand_index_joint2',
               'right_hand_mid_joint1', 'right_hand_mid_joint2', 'right_hand_ring_joint1', 'right_hand_ring_joint2',
               'right_hand_pinky_joint1', 'right_hand_pinky_joint2']      # = XHand communication ids 0..11
ACTION_NAMES = [f'arm_joint_{i}.pos' for i in range(6)]+[f'hand_joint_{i}.pos' for i in range(12)]
PRESS = {'thumb': (1, 2), 'index': (4, 5), 'middle': (6, 7)}             # flexion joints (hand indices)
TARGET_N = {'thumb': 2., 'index': 1., 'middle': 1.}
SENSOR = {'thumb': 0, 'index': 1, 'middle': 2}                           # XHand fingertip sensor ids (check: probe)
PREMOVE_RAD_S, PREMOVE_HAND_RAD_S = .15, .5
CLOSE_RAD_S = .4              # hand joint speed of the force-stopped close
CLOSE_OVERSHOOT = 1.3         # the close may go this far past the simulation's closed posture (x its travel)
HOLD_S = 2.
CAMERAS = {'scene_front': '347622074420', 'scene_left': '347622075196'}


# ---------------------------------------------------------------- trajectory (no robot)
def load_traj(d: Path, force: bool = False):
    rep = json.loads((d/'report.json').read_text())
    if rep.get('status') != 'ok' and not force:
        raise SystemExit(f'{d}/report.json: status {rep.get("status")}, checks {rep.get("checks")} (not sent; '
                         f'--force-unchecked to override)')
    z = np.load(d/'traj.npz', allow_pickle=False)
    names = [str(n) for n in z['names']]
    if names != ARM_JOINTS+HAND_JOINTS:
        raise SystemExit(f'joint order of {d}/traj.npz is not the robot\'s: {names}')
    return np.asarray(z['targets'], float), segments([str(n) for n in z['phase_names']], z['phase_start']), rep


def segments(phase_names, phase_start) -> dict:
    """{phase: (start, end)} from real_traj's markers: 'after_X' at tick i ends phase X; the first phase begins at
    the 'start' marker."""
    out, prev = {}, int(phase_start[0])
    for n, s in zip(phase_names[1:], phase_start[1:]):
        out[n.removeprefix('after_')] = (prev, int(s))
        prev = int(s)
    return out


def resample(T, start: int, end: int, hz: float, slow: float):
    """Rows of the simulation's 60 Hz targets T[start:end] at the robot's rate, time stretched by slow."""
    n = max(1, int(round((end-start)/SIM_HZ*slow*hz)))
    idx = np.clip(np.round(start+np.arange(1, n+1)*(end-start)/n).astype(int)-1, start, end-1)
    return T[idx]


def ramp(q0, q1, hz: float, arm_rad_s: float = PREMOVE_RAD_S, hand_rad_s: float = PREMOVE_HAND_RAD_S):
    """Joint-space straight line q0 -> q1 at most these speeds."""
    d = np.abs(np.asarray(q1, float)-np.asarray(q0, float))
    t = max(d[:6].max()/arm_rad_s, d[6:].max()/hand_rad_s, 1/hz)
    n = int(np.ceil(t*hz))
    return np.asarray(q0, float)+np.linspace(0, 1, n+1)[1:, None]*(np.asarray(q1, float)-q0)


class ForceClose:
    """Per pressing finger: advance its flexion joints from start toward the goal (and past it, up to
    CLOSE_OVERSHOOT x the travel) at CLOSE_RAD_S, until its tared fingertip force reaches the target."""

    def __init__(self, start, goal, fingers, hz: float, targets=TARGET_N):
        self.start, self.goal = np.asarray(start, float), np.asarray(goal, float)
        self.fingers = list(fingers)
        self.targets = {f: float(targets[f]) for f in self.fingers}
        self.hz = hz
        self.s = {f: 0. for f in self.fingers}        # progress: 0 = start, 1 = the simulation's closed posture
        self.done = {f: False for f in self.fingers}
        self.tare = None
        self.cur = self.start.copy()

    def step(self, force: dict) -> np.ndarray:
        """force: finger -> |F| (N). Returns the 12 hand targets."""
        if self.tare is None:
            self.tare = dict(force)
        for f in self.fingers:
            if self.done[f]:
                continue
            if force[f]-self.tare[f] >= self.targets[f]:
                self.done[f] = True
                continue
            j = list(PRESS[f])
            travel = max(np.abs(self.goal[j]-self.start[j]).max(), 1e-6)
            self.s[f] = min(self.s[f]+CLOSE_RAD_S/self.hz/travel, CLOSE_OVERSHOOT)
            self.done[f] = self.s[f] >= CLOSE_OVERSHOOT
            self.cur[j] = self.start[j]+self.s[f]*(self.goal[j]-self.start[j])
        return self.cur.copy()

    def finished(self) -> bool:
        return all(self.done.values())


# ---------------------------------------------------------------- robot
def build_robot(a):
    """lerobot UR7eXHand as ur7e_xhand_deploy_pi0_client.build_robot, without cameras."""
    import importlib
    ur7e_config = importlib.import_module('lerobot.robots.ur7e.ur7e_config')
    ur7e_xhand = importlib.import_module('lerobot.robots.ur7e_xhand.ur7e_xhand')
    ur7e_xhand_config = importlib.import_module('lerobot.robots.ur7e_xhand.ur7e_xhand_config')
    xhand_config = importlib.import_module('lerobot.robots.xhand.xhand_config')
    cfg = ur7e_xhand_config.UR7eXHandConfig(
        arm_config=ur7e_config.UR7eConfig(robot_ip=a.arm_ip, control_mode='servoj', speed=.9, acceleration=.5,
                                          servo_time=1/a.hz, servo_lookahead_time=1/a.hz,
                                          max_relative_target=a.max_relative_target, cameras={}),
        hand_config=xhand_config.XHandConfig(protocol=a.hand_protocol, serial_port=a.hand_serial_port,
                                             ethercat_interface=a.hand_ethercat_interface, control_frequency=a.hz,
                                             cameras={}),
        cameras={}, synchronize_actions=True, action_timeout=max(.2, 2/a.hz), camera_read_timeout_ms=80.,
        check_arm_hand_collision=True, emergency_stop_both=True)
    return ur7e_xhand.UR7eXHand(cfg)


def joints_of(obs) -> np.ndarray:
    missing = [n for n in ACTION_NAMES if n not in obs]
    if missing:
        raise KeyError(f'observation lacks {missing}')
    return np.array([float(obs[n]) for n in ACTION_NAMES])


def forces_of(obs, sensor=SENSOR) -> dict:
    out = {}
    for f, k in sensor.items():
        keys = [f'hand_tactile_sensor_{k}.calc_force.{x}' for x in 'xyz']
        if not all(key in obs for key in keys):
            raise KeyError(f'observation lacks {keys} (fingertip force of {f}); run probe')
        out[f] = float(np.linalg.norm([float(obs[key]) for key in keys]))
    return out


def require_root(a):
    import os
    if a.hand_protocol == 'EtherCAT' and hasattr(os, 'geteuid') and os.geteuid() != 0:
        raise SystemExit(f'XHand EtherCAT needs root: sudo -E {Path(sys.executable).resolve()} {" ".join(sys.argv)}')


def cmd_probe(a):
    require_root(a)
    robot = build_robot(a)
    robot.connect(calibrate=False)
    try:
        obs = robot.get_observation()
        q = joints_of(obs)
        print('arm (rad):', np.round(q[:6], 4).tolist(), ' deg:', np.round(np.rad2deg(q[:6]), 1).tolist())
        print('hand (rad):', np.round(q[6:], 4).tolist())
        for n, v in zip(HAND_JOINTS, q[6:]):
            print(f'  {n:32s} {v: .4f}')
        try:
            print('fingertip |F| (N):', {f: round(v, 3) for f, v in forces_of(obs).items()})
        except KeyError as e:
            print('no fingertip force:', e)
        print('observation keys:', sorted(k for k in obs if not hasattr(obs[k], 'shape') or np.ndim(obs[k]) == 0))
    finally:
        robot.disconnect()


def cmd_capture(a):
    import pyrealsense2 as rs
    from PIL import Image
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(cameras={}, intrinsics={})
    scales = []
    for cam, serial in CAMERAS.items():
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        prof = pipe.start(cfg)
        try:
            scale = prof.get_device().first_depth_sensor().get_depth_scale()
            align = rs.align(rs.stream.color)
            for _ in range(a.warmup):                   # auto exposure settles
                pipe.wait_for_frames()
            fs = align.process(pipe.wait_for_frames())
            d, c = fs.get_depth_frame(), fs.get_color_frame()
            k = c.profile.as_video_stream_profile().intrinsics
            Image.fromarray(np.asanyarray(d.get_data()).astype(np.uint16)).save(a.out/f'{cam}_depth.png')
            Image.fromarray(np.asanyarray(c.get_data())).save(a.out/f'{cam}_color.png')
            meta['cameras'][cam] = dict(serial=serial, depth_scale=scale, width=k.width, height=k.height)
            meta['intrinsics'][cam] = [[k.fx, 0., k.ppx], [0., k.fy, k.ppy], [0., 0., 1.]]
            scales.append(scale)
        finally:
            pipe.stop()
    if len(set(scales)) != 1:
        raise SystemExit(f'cameras report different depth scales {scales}')
    meta['depth_scale'] = scales[0]
    meta['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (a.out/'capture.json').write_text(json.dumps(meta, indent=1)+'\n')
    print('wrote', a.out, json.dumps(meta['intrinsics']), flush=True)


def cmd_run(a):
    T, seg, rep = load_traj(a.traj, a.force_unchecked)
    need = {'descend', 'close', 'lift'}
    if not need <= set(seg):
        raise SystemExit(f'phases {sorted(seg)} lack {sorted(need-set(seg))}')
    plan = json.loads(Path(rep['plan']).read_text()).get('plan', {}) if Path(rep['plan']).exists() else {}
    fingers = [f for f in (plan.get('press') or ('thumb', 'index', 'middle')) if f in PRESS]
    targets = dict(TARGET_N, **{f: float(v) for f, v in (plan.get('forces') or {}).items() if f in PRESS})
    sensor = dict(SENSOR, **dict(zip(('thumb', 'index', 'middle'), a.sensors)))
    pre_end = seg['correct'][1] if 'correct' in seg else seg['descend'][1]
    approach = resample(T, 0, pre_end, a.hz, a.slow)                  # settle + approach + descend (+ correct)
    c0, c1 = seg['close']
    close_ref = resample(T, c0, c1, a.hz, a.slow)                       # the other hand joints during the close
    lift = resample(T, *seg['lift'], a.hz, a.slow)
    print(f'trajectory {a.traj}: {len(T)} sim ticks; fingers {fingers}, targets {targets}, sensors {sensor}')
    print(f'robot ticks at {a.hz} Hz (x{a.slow} slower): approach+descend {len(approach)}, close <= '
          f'{int(len(close_ref)*CLOSE_OVERSHOOT)+a.hz*3}, lift {len(lift)}, hold {int(HOLD_S*a.hz)}')
    if a.hand_protocol == 'EtherCAT' and not a.offline:
        require_root(a)
    if a.offline:
        return
    robot = build_robot(a)
    log = dict(t=[], phase=[], sent=[], q=[], force=[])
    dt = 1/a.hz

    def tick(target, phase, obs=None):
        t0 = time.perf_counter()
        obs = obs if obs is not None else robot.get_observation()
        q = joints_of(obs)
        try:
            f = forces_of(obs, sensor)
        except KeyError:
            f = {k: float('nan') for k in sensor}
        if not a.dry_run:
            robot.send_action({n: float(v) for n, v in zip(ACTION_NAMES, target)})
        log['t'].append(time.time()); log['phase'].append(phase); log['sent'].append(np.asarray(target, float))
        log['q'].append(q); log['force'].append([f[k] for k in ('thumb', 'index', 'middle')])
        time.sleep(max(0., dt-(time.perf_counter()-t0)))
        return q, f

    def gate(name):
        print(f'--- {name}', flush=True)
        if a.step:
            input(f'ENTER: {name} (Ctrl+C stops) ')

    robot.connect(calibrate=False)
    try:
        q = joints_of(robot.get_observation())
        diff = np.abs(T[0]-q)
        print('current -> start: max arm', round(float(np.rad2deg(diff[:6].max())), 1), 'deg, max hand',
              round(float(diff[6:].max()), 3), 'rad', flush=True)
        if diff[:6].max() > np.deg2rad(a.max_premove_deg):
            raise SystemExit(f'the arm is {np.rad2deg(diff[:6].max()):.1f} deg from the start pose '
                             f'(> --max-premove-deg {a.max_premove_deg}): move it near the simulation home first')
        gate('premove to the start pose')
        for t in ramp(q, T[0], a.hz):
            tick(t, 'premove')
        gate('approach and descend')
        for t in approach:
            tick(t, 'approach')
        gate('close (force-stopped)')
        hand_start = approach[-1][6:].copy()
        fc = ForceClose(hand_start, T[c1-1][6:], fingers, a.hz, targets)
        arm = approach[-1][:6].copy()
        k = 0
        while not fc.finished() and k < len(close_ref)*CLOSE_OVERSHOOT+a.hz*3:
            obs = robot.get_observation()
            f = forces_of(obs, sensor)
            ref = close_ref[min(k, len(close_ref)-1)]
            h = ref[6:].copy()
            h[[j for fi in fingers for j in PRESS[fi]]] = fc.step(f)[[j for fi in fingers for j in PRESS[fi]]]
            arm = ref[:6].copy()
            tick(np.r_[arm, h], 'close', obs)
            k += 1
        reached = {fi: fc.done[fi] and fc.s[fi] < CLOSE_OVERSHOOT for fi in fingers}
        print('close:', {fi: dict(reached=reached[fi], progress=round(fc.s[fi], 2)) for fi in fingers}, flush=True)
        if not all(reached.values()):
            print('not every finger reached its force: no lift; opening', flush=True)
            lift = lift[:0]
        hand = h.copy()
        gate('lift and hold')
        for t in lift:
            tick(np.r_[t[:6], hand], 'lift')
        for _ in range(int(HOLD_S*a.hz) if len(lift) else 0):
            tick(np.r_[lift[-1][:6], hand], 'hold')
        if not a.no_place:
            gate('place back, open, retreat')
            for t in lift[::-1]:
                tick(np.r_[t[:6], hand], 'place')
            for t in ramp(np.r_[arm, hand], np.r_[arm, hand_start], a.hz):
                tick(t, 'open')
            for t in approach[::-1][:len(approach)//2]:
                tick(t, 'retreat')
    except KeyboardInterrupt:
        print('stopped by the user', flush=True)
    finally:
        if log['t']:
            a.out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.out/'exec_log.npz', t=np.asarray(log['t']), phase=np.asarray(log['phase']),
                                sent=np.asarray(log['sent']), q=np.asarray(log['q']), force=np.asarray(log['force']),
                                dry_run=np.asarray(a.dry_run))
            print('log', a.out/'exec_log.npz', flush=True)
        try:
            robot.stop()
        finally:
            robot.disconnect()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('probe', 'run'):
        s = sub.add_parser(name)
        s.add_argument('--arm-ip', default='192.168.1.102')
        s.add_argument('--hz', type=int, default=15, help='arm / hand control rate (servoj)')
        s.add_argument('--max-relative-target', type=float, default=.08, help='lerobot per-step joint limit (rad)')
        s.add_argument('--hand-protocol', choices=['RS485', 'EtherCAT'], default='EtherCAT')
        s.add_argument('--hand-serial-port', default='/dev/ttyUSB0')
        s.add_argument('--hand-ethercat-interface', default='')
        if name == 'run':
            s.add_argument('--traj', type=Path, required=True, help='real_traj.py --out directory')
            s.add_argument('--out', type=Path, default=None, help='default: <traj>/exec')
            s.add_argument('--slow', type=float, default=3., help='time stretch of the simulation trajectory')
            s.add_argument('--sensors', type=int, nargs=3, default=[SENSOR[f] for f in ('thumb', 'index', 'middle')],
                           help='fingertip sensor ids of thumb, index, middle')
            s.add_argument('--max-premove-deg', type=float, default=30.)
            s.add_argument('--dry-run', action='store_true', help='connect and read, send nothing')
            s.add_argument('--offline', action='store_true', help='only check the trajectory, no robot')
            s.add_argument('--step', action='store_true', help='ENTER before each phase')
            s.add_argument('--no-place', action='store_true')
            s.add_argument('--force-unchecked', action='store_true', help='run a trajectory real_traj rejected')
    c = sub.add_parser('capture')
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--warmup', type=int, default=30, help='frames before the captured one')
    a = ap.parse_args(argv)
    if a.cmd == 'run' and a.out is None:
        a.out = a.traj/'exec'
    dict(probe=cmd_probe, capture=cmd_capture, run=cmd_run)[a.cmd](a)


if __name__ == '__main__':
    main()
