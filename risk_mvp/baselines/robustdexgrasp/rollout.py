"""训练 70 次策略决策。评测采用上游的额外 30 次决策，然后同条件提起和保持。"""

import time
import numpy as np
import torch

from risk_mvp.frontend.slip_reflex import lift_profile
from .env import SCALE
from .features import Features, PROPRIO, CONTACT, tensor
from .protocol import Recorder


def command(env, target, delay=False):
    sc = env.sc
    target = np.clip(target, sc.lower, sc.upper)
    # 执行器延迟 10 ms。每 5 个物理步只读一次五指力。
    prior = sc.target
    lag = env.rng.random(sc.E) < 0.5 if delay else np.zeros(sc.E, bool)
    if lag.any():
        sc.robot.control_dofs_position(np.where(lag[:, None], prior, target), sc.idx)
    sc.target = target
    for j in range(60):
        if j == (3 if lag.any() else 0):
            sc.robot.control_dofs_position(target, sc.idx)
        sc.scene.step(update_visualizer=False)
        if env.rec and j % 5 == 4:
            env.rec.sample()


def lift(env, action):
    sc = env.sc
    pos, quat = sc.wrist_pose()
    goal, err = sc.ik(pos + [0, 0, 0.05], quat)
    good = (np.linalg.norm(err[:, :3], axis=1) < 0.001) & (np.linalg.norm(err[:, 3:], axis=1) < 0.01)
    env.valid &= good & np.isfinite(goal).all(1)
    start = sc.target[:, :6].copy()
    goal[~env.valid] = start[~env.valid]
    target = sc.target.copy()
    for i in range(240):
        target[:, :6] = start + (goal - start) * lift_profile(min(i + 1, 120))
        if i % 12 == 0:
            target[:, 6:] = sc.q()[:, 6:] + action[:, 6:] * SCALE[6:]
        sc.step(np.where(env.valid[:, None], target, sc.target))
        env.rec.sample(i >= 119)
    return env.rec.results(env.valid)


@torch.no_grad()
def rollout(env, model, seed, evaluate=False, damage=False):
    if env.test and (not evaluate or not model.student):
        raise ValueError("测试集只评估冻结的学生")
    tick = time.monotonic()
    env.reset(seed, model.student, evaluate)
    sc = env.sc
    if not env.test and (damage or evaluate):
        env.rec = Recorder(sc, env.lays)
        env.rec.blocks = env
    inputs = Features(env)
    public, expert, _ = inputs.read()
    history = None
    path = []
    alive = torch.as_tensor(env.valid.copy(), device="cuda")
    broken = np.zeros(sc.E, bool)
    env.costs = dict(setup_s=time.monotonic() - tick, physics_s=0.0, features_s=0.0)
    for t in range(100 if evaluate else 70):
        action, history, mean = model.act(public, expert, history, evaluate)
        a = action.cpu().numpy()
        if not np.isfinite(a).all():
            raise ValueError("非有限动作")
        target = sc.q() + SCALE * a
        tic = time.monotonic()
        command(env, np.where(env.valid[:, None], target, sc.target), not evaluate)
        if t in (0, 34, 69):
            torch.cuda.synchronize()
        env.costs["physics_s"] += time.monotonic() - tic
        if evaluate and t == 99:
            return lift(env, a)
        tic = time.monotonic()
        new_public, new_expert, r = inputs.read()
        env.costs["features_s"] += time.monotonic() - tic
        if not evaluate:
            done = (new_expert[:, PROPRIO + CONTACT : PROPRIO + CONTACT + 18] < 0).any(1)
            r -= 10 * done
            if damage:
                # 连续三帧超过阈值后，本回合剩余每个策略步扣 5 分。
                f = np.asarray(env.rec.forces[-14:])
                broken |= (np.minimum(np.minimum(f[:-2], f[1:-1]), f[2:]) > env.limits[:, None]).any(
                    (0, 2)
                )
                r -= 5 * tensor(broken)
            path.append(
                (
                    public,
                    expert,
                    history if model.student else public[:, :0],
                    action,
                    mean,
                    r,
                    alive,
                    done,
                )
            )
            alive = alive & ~done
        public, expert = new_public, new_expert
    return tuple(torch.stack(t) for t in zip(*path)), expert


def statistics(samples):
    x = samples[1][samples[6]]
    return dict(
        reward=float(samples[5][samples[6]].mean()),
        contact=float((x[:, PROPRIO : PROPRIO + 13].sum(1) > 0).float().mean()),
        terminal=int((samples[6] & samples[7]).sum()),
    )
