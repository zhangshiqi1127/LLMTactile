"""Shared return to the deployed UR7e and XHand home poses."""
import time

import numpy as np

from risk_mvp.frontend import real_exec as R


def return_home(robot, poll, hz, arm, *, arm_only=False):
    driver = robot if arm_only else robot.arm
    label = 'UR7e' if arm_only else 'UR7e 和 XHand'

    def read():
        poll()
        obs = robot.get_observation()
        q = np.array([obs[f'joint_{j}.pos'] for j in range(6)], float) if arm_only else R.joints_of(obs)
        poll()
        if not np.isfinite(q).all():
            raise RuntimeError('Invalid joint feedback')
        return q

    start = read()
    home = np.asarray(driver.config.home_position, float)
    if not arm_only:
        home = np.r_[home, robot.hand.config.home_position_rad]
    if home.shape != ((6,) if arm_only else (18,)) or not np.isfinite(home).all():
        raise ValueError('Invalid configured home position')
    pose = arm.fk(start[:6])
    waypoints = []
    current = start.copy()
    # The grasp workspace has the tabletop at base z=0. Retract vertically
    # before sweeping back from a low grasp, keeping the wrist orientation.
    height = pose[2, 3]
    if height < .22 and np.max(np.abs(start[:6]-home[:6])) > .01:
        pos = pose[:3, 3].copy()
        for z in np.linspace(height, .22, int(np.ceil((.22-height)/.004))+1)[1:]:
            poll()
            pos[2] = z
            q = arm.ik(pos, pose[:3, :3], current[:6])
            if np.max(np.abs(q-current[:6])) > .1:
                raise RuntimeError('Discontinuous vertical retreat')
            current = np.r_[q, start[6:]]
            waypoints.append(current)
    waypoints.append(home)
    prev = start
    for i, goal in enumerate(waypoints):
        if i == len(waypoints)-1:
            print(label+' 正在回位', flush=True)
        elif i == 0:
            print('腕部正在竖直抬高', flush=True)
        for target in R.ramp(prev, goal, hz):
            t = time.monotonic()
            actual = read()
            if np.max(np.abs(actual[:6]-prev[:6])) > .12:
                raise RuntimeError('UR7e is not tracking the return path')
            driver.send_action({f'joint_{j}.pos': float(v) for j, v in enumerate(target[:6])})
            poll()
            if not arm_only:
                robot.hand.send_action({f'joint_{j}.pos': float(v) for j, v in enumerate(target[6:])})
            prev = target
            poll(max(0., 1/hz-(time.monotonic()-t)))
    # The hand follows the ramp but does not gate the next arm motion.
    for _ in range(2*hz):
        err = np.abs(read()[:6]-home[:6])
        if err.max() <= .02:
            print('UR7e 已回位' + ('' if arm_only else '，XHand 回位指令已发送'), flush=True)
            return
        poll(1/hz)
    raise RuntimeError(f'UR7e 未确认回位，最大误差 {err.max():.3f} rad')
