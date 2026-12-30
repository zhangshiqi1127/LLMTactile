"""G 的只读接触诊断。三个时刻的物体坐标系快照，不参与候选选择、力控或成功判定。"""
from contextlib import contextmanager
from itertools import combinations
from unittest.mock import patch

import numpy as np

from risk_mvp.frontend import hundred_f_jobs as F

PHASES = ("close", "lift", "hold")


def local_pairs(contacts):
    """单阶段同侧对夹的几何线索，返回“内侧指:外侧指”。方向来自物体所受的力。"""
    pairs = []
    for a, b in combinations(contacts, 2):
        p = np.asarray([contacts[f]["point"][:2] for f in (a, b)], float)
        radius = np.linalg.norm(p, axis=1)
        if np.any(radius < 1e-9):
            continue
        u, v = p / radius[:, None]
        x, y = (np.asarray(contacts[f]["normal_in"], float) for f in (a, b))
        # 两个接触点位于同侧扇区，法向互相对抗。只诊断，不能据此证明持续夹持。
        if u @ v <= 0.5 or x @ y >= 0:
            continue
        ra, rb = u @ x[:2], v @ y[:2]
        if ra > 0.2 and rb < -0.2:
            pairs.append(f"{a}:{b}")
        elif rb > 0.2 and ra < -0.2:
            pairs.append(f"{b}:{a}")
    return pairs


@contextmanager
def record_contacts():
    """包住 F.simulate_batch，在同一次执行中记录施力指相对物体的接触点和内法向。"""
    evaluate = F._evaluate_object

    def observed(oid, policy, lays, runner, seed, *args, **kwargs):
        run = runner.run
        samples = {lay["layout"]: {} for lay in lays}

        def capture(plans, on_phase_end=None):
            def at_end(fs, envs, phase):
                if phase in PHASES:
                    data = runner.sc.finger_contacts()
                    centers, rotations = runner.sc.object_pose()
                    for e in envs:
                        fingers = plans[e].get("press") or F.H.L.FINGER_SETS[fs]["fingers"]
                        inv = rotations[e].T
                        snapshot = {}
                        for f in fingers:
                            c = data[f]
                            if c["has"][e] and c["fn"][e] > 0.05:
                                snapshot[f] = dict(
                                    point=(inv @ (c["point"][e] - centers[e])).tolist(),
                                    normal_in=(inv @ c["normal"][e]).tolist(),
                                    fn=float(c["fn"][e]),
                                )
                        samples[e][phase] = snapshot
                if on_phase_end is not None:
                    on_phase_end(fs, envs, phase)

            return run(plans, on_phase_end=at_end)

        with patch.object(runner, "run", capture):
            rows = evaluate(oid, policy, lays, runner, seed, *args, **kwargs)
        for row in rows:
            row["contacts"] = samples[row["layout"]]
        return rows

    with patch.object(F, "_evaluate_object", observed):
        yield
