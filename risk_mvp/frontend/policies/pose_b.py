"""在定位扰动下检查接触，再按单位重量所需的单指峰值力选姿。"""
import numpy as np

from risk_mvp.frontend import api, grasp_need, kin
from risk_mvp.frontend.policies import agent_O02 as previous
from risk_mvp.grasp.library import FINGER_HAND_COLS

NAMES = ('base', 'down', 'turn', 'switch', 'up', 'open')
# 相对位姿偏差取观测噪声的一个标准差，保持物体和桌面不动。
SHIFTS = np.vstack((np.diag(api.CENTER_NOISE_M), -np.diag(api.CENTER_NOISE_M)))
MIN_HITS = 5
MAX_LAG = 30  # 60 Hz 下 0.5 秒
MAX_DRIFT = .008  # 米


def pose_options(obs):
    plans = previous.pose_options(obs)
    base = plans[0]
    plans.append(dict(base, offset=base['offset'] + np.array([0., 0., .006])))
    opened, _, press = kin.hand_fields(base)
    # 只调整施力指的初始弯曲程度，保持合拢目标和手型。
    for finger in press:
        cols = list(FINGER_HAND_COLS[finger])
        opened[cols] = np.maximum(api.HAND_LOWER[cols], opened[cols] - .08)
    wider = dict(base, hand_open=opened)
    wider.pop('aperture', None)
    plans.append(wider)
    return plans


def contacts_ok(check, reference):
    if check['predicted'] != 'ok' or check['table_while_closing']:
        return False
    touches = check['touch']
    if len(touches) < 2 or touches.keys() != reference.keys():
        return False
    ticks = [v['tick'] for v in touches.values()]
    return max(ticks) - min(ticks) <= MAX_LAG and all(
        np.linalg.norm(np.subtract(t['point'], reference[f]['point'])) <= MAX_DRIFT
        for f, t in touches.items())


def select(obs):
    plans = pose_options(obs)
    needs, hits = [], [None] * len(plans)
    checks = []
    for p in plans:
        r = kin.check(obs, p)
        checks.append(r)
        need = grasp_need.plan_need(obs, p, r) if contacts_ok(r, r['touch']) else np.inf
        needs.append(float(need) if np.isfinite(need) else None)

    # 等价于先筛再取最小值。按力从小到大验证，找到可行解后跳过较贵的候选。
    for i in sorted((j for j, v in enumerate(needs) if v is not None), key=needs.__getitem__):
        p = plans[i]
        hits[i] = sum(contacts_ok(kin.check(obs, dict(p, offset=p['offset'] + delta)),
                                  checks[i]['touch']) for delta in SHIFTS)
        if hits[i] >= MIN_HITS:
            return p, dict(index=i, fallback=False, needs=needs, hits=hits)
    return plans[0], dict(index=0, fallback=True, needs=needs, hits=hits)


def plan(obs):
    return select(obs)[0]
