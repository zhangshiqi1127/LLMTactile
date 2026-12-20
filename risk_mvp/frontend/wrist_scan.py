"""Repeat the taught UR7e poses, recording fresh D405 images and measured joints."""
import json
from pathlib import Path
import time

import numpy as np

from risk_mvp.frontend import real_exec as R
from risk_mvp.frontend.robot_home import return_home
from risk_mvp.frontend.wrist_views import capture, view_names

CONFIG = Path(__file__).resolve().parents[2]/'configs/v1/wrist_scan.json'


def scan(run, args, robot, arm, poll):
    config = json.loads(CONFIG.read_text())
    names = view_names(args.views)
    missing = set(names)-config['joint_positions_rad'].keys()
    if missing:
        raise SystemExit(f'缺少示教位置 {sorted(missing)}')
    config['selected_views'] = names
    targets = {n: np.asarray(config['joint_positions_rad'][n], float) for n in names}
    for name, q in targets.items():
        if (q.shape != (6,) or not np.isfinite(q).all()
                or np.any(q < arm.bounds[0]) or np.any(q > arm.bounds[1])):
            raise ValueError(f'Invalid taught arm pose: {name}')
    (run/'wrist_scan.json').write_text(json.dumps(config, indent=2))

    def position(name, rx):
        if name == names[0]:
            return_home(robot, poll, args.hz, arm)
        print(f'正在前往定位视角 {name}', flush=True)
        goal = targets[name]

        def read():
            poll()
            actual = np.asarray(rx.getActualQ(), float)
            if actual.shape != (6,) or not np.isfinite(actual).all():
                raise ValueError('Invalid arm feedback')
            return actual

        start = read()
        # Smoothstep has a maximum slope of 1.5. Keep peak speed within
        # the same limit as the arm home motion.
        count = max(1, int(np.ceil(1.5*np.max(abs(goal-start))*args.hz/R.PREMOVE_RAD_S)))
        prev = start
        for tick in range(1, count+2*args.hz+1):
            t0 = time.monotonic()
            actual = read()
            if np.max(abs(actual-prev)) > .12:
                raise RuntimeError(f'{name} 机械臂未跟随目标')
            if tick > count and np.max(abs(actual-goal)) < .005:
                return goal
            u = min(1., tick/count)
            prev = start+(goal-start)*(u*u*(3-2*u))
            poll()
            robot.arm.send_action({f'joint_{i}.pos': float(v) for i, v in enumerate(prev)})
            poll(max(0., 1/args.hz-(time.monotonic()-t0)))
        raise RuntimeError(f'{name} 未到位')

    capture(run/'raw', args.arm_ip, position=position, poll=poll, expected_serial=config['serial'],
            receiver=getattr(robot.arm, '_rtde_receive', None), count=args.views)
    poll()
