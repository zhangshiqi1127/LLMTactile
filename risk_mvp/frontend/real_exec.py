#!/usr/bin/env python3
"""UR7e + XHand I/O and terminal controls for direct PoseCoder execution.

Use probe to read joint and tactile feedback, capture for fixed-camera RGB-D,
and scripts/grasp_ac for grasping.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import termios
import tty
from contextlib import contextmanager
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .xhand_units import sdk_force_N
else:
    from xhand_units import sdk_force_N

ARM_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint',
              'wrist_3_joint']
HAND_JOINTS = ['right_hand_thumb_bend_joint', 'right_hand_thumb_rota_joint1', 'right_hand_thumb_rota_joint2',
               'right_hand_index_bend_joint', 'right_hand_index_joint1', 'right_hand_index_joint2',
               'right_hand_mid_joint1', 'right_hand_mid_joint2', 'right_hand_ring_joint1', 'right_hand_ring_joint2',
               'right_hand_pinky_joint1', 'right_hand_pinky_joint2']      # = XHand communication ids 0..11
ACTION_NAMES = [f'arm_joint_{i}.pos' for i in range(6)]+[f'hand_joint_{i}.pos' for i in range(12)]
SENSOR = {'thumb': 0, 'index': 1, 'middle': 2}                           # XHand fingertip sensor ids (check: probe)
PREMOVE_RAD_S, PREMOVE_HAND_RAD_S = .15, .5
CLOSE_RAD_S = .4              # hand joint speed of the force-stopped close
HOLD_S = 2.
CAMERAS = {'scene_front': '347622074420', 'scene_left': '347622075196'}


def ramp(q0, q1, hz: float, arm_rad_s: float = PREMOVE_RAD_S, hand_rad_s: float = PREMOVE_HAND_RAD_S):
    """Joint-space straight line q0 -> q1 at most these speeds."""
    d = np.abs(np.asarray(q1, float)-np.asarray(q0, float))
    t = max(d[:6].max()/arm_rad_s, d[6:].max(initial=0.)/hand_rad_s, 1/hz)
    n = int(np.ceil(t*hz))
    return np.asarray(q0, float)+np.linspace(0, 1, n+1)[1:, None]*(np.asarray(q1, float)-q0)


def build_robot(a):
    """lerobot UR7eXHand as ur7e_xhand_deploy_pi0_client.build_robot, without cameras."""
    import importlib
    ur7e_config = importlib.import_module('lerobot.robots.ur7e.ur7e_config')
    if getattr(a, 'arm_only', False):
        from lerobot.robots.ur7e.ur7e import UR7e
        return UR7e(ur7e_config.UR7eConfig(
            robot_ip=a.arm_ip, control_mode='servoj', speed=.9, acceleration=.5,
            servo_time=1/a.hz, servo_lookahead_time=1/a.hz,
            max_relative_target=a.max_relative_target, cameras={}))
    ur7e_xhand = importlib.import_module('lerobot.robots.ur7e_xhand.ur7e_xhand')
    ur7e_xhand_config = importlib.import_module('lerobot.robots.ur7e_xhand.ur7e_xhand_config')
    xhand_config = importlib.import_module('lerobot.robots.xhand.xhand_config')
    cfg = ur7e_xhand_config.UR7eXHandConfig(
        arm_config=ur7e_config.UR7eConfig(robot_ip=a.arm_ip, control_mode='servoj', speed=.9, acceleration=.5,
                                          servo_time=1/a.hz, servo_lookahead_time=1/a.hz,
                                          max_relative_target=a.max_relative_target, cameras={}),
        hand_config=xhand_config.XHandConfig(protocol=a.hand_protocol, serial_port=a.hand_serial_port,
                                             ethercat_interface=a.hand_ethercat_interface,
                                             control_frequency=getattr(a, 'hand_hz', a.hz),
                                             cameras={}),
        cameras={}, synchronize_actions=True, action_timeout=max(.2, 2/a.hz), camera_read_timeout_ms=80.,
        check_arm_hand_collision=True, emergency_stop_both=True)
    return ur7e_xhand.UR7eXHand(cfg)


def joints_of(obs) -> np.ndarray:
    missing = [n for n in ACTION_NAMES if n not in obs]
    if missing:
        raise KeyError(f'observation lacks {missing}')
    return np.array([float(obs[n]) for n in ACTION_NAMES])


def force_vectors_of(obs, sensor=SENSOR) -> dict:
    """Uncorrected fingertip XYZ vectors in N in each sensor frame."""
    out = {}
    for f, k in sensor.items():
        keys = [f'hand_tactile_sensor_{k}.calc_force.f{x}' for x in 'xyz']
        if not all(key in obs for key in keys):
            raise KeyError(f'observation lacks {keys} (fingertip force of {f}); run probe')
        out[f] = sdk_force_N([float(obs[key]) for key in keys])
    return out


def forces_of(obs, sensor=SENSOR, *, tare=None) -> dict:
    """Subtract the per-axis baseline before computing each resultant in N."""
    vectors = force_vectors_of(obs, sensor)
    return {f: float(np.linalg.norm(v if tare is None else v-tare[f]))
            for f, v in vectors.items()}


def require_root(a):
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


@contextmanager
def stop_keys():
    """Keep SIGINT enabled and read stop keys without a newline."""
    if not sys.stdin.isatty():
        raise SystemExit('Robot control requires a foreground terminal for stopping')
    fd = sys.stdin.fileno()
    if os.tcgetpgrp(fd) != os.getpgrp():
        raise SystemExit('Robot control requires a foreground terminal')
    old = termios.tcgetattr(fd)

    def poll(timeout=0., *, confirm=False, watch_enter=False, watch_close=False, watch_lift=False):
        deadline = time.monotonic() + timeout
        while True:
            wait = None if confirm else max(0., deadline - time.monotonic())
            if not select.select([fd], [], [], wait)[0]:
                return
            keys = os.read(fd, 4096)
            if not keys or any(k in b'qQ \x1b\x03' for k in keys):
                raise KeyboardInterrupt
            if (confirm or watch_enter) and (b'\r' in keys or b'\n' in keys):
                return True

            if watch_lift and keys in (b'l', b'L'):
                return 'lift'
            if watch_close and keys in (b'c', b'C'):
                return 'close'

    try:
        tty.setcbreak(fd)
        print('Stop motion commands: q / Space / Esc / Ctrl+C. XHand may retain its last target.', flush=True)
        yield poll
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old)


@contextmanager
def connected_robot(args, poll):
    """Stop before disconnecting on normal exit, interruption or errors."""
    robot = build_robot(args)
    poll()
    robot.connect(calibrate=False)
    try:
        yield robot
    finally:
        try:
            if not robot.stop():
                raise RuntimeError('Robot stop failed')
        finally:
            robot.disconnect()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('probe')
    s.add_argument('--arm-ip', default='192.168.1.102')
    s.add_argument('--hz', type=int, default=15, help='arm / hand control rate (servoj)')
    s.add_argument('--max-relative-target', type=float, default=.08, help='lerobot per-step joint limit (rad)')
    s.add_argument('--hand-protocol', choices=['RS485', 'EtherCAT'], default='EtherCAT')
    s.add_argument('--hand-serial-port', default='/dev/ttyUSB0')
    s.add_argument('--hand-ethercat-interface', default='')
    c = sub.add_parser('capture')
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--warmup', type=int, default=30, help='frames before the captured one')
    a = ap.parse_args(argv)
    dict(probe=cmd_probe, capture=cmd_capture)[a.cmd](a)


if __name__ == '__main__':
    main()
