"""H 的离台判据。只读同一次执行的状态，保留旧成绩和 G 的触点快照。"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from risk_mvp import scene
from risk_mvp.frontend import hundred_f_jobs as F
from risk_mvp.grasp.episode import CONTROL_HZ, PHASE_TICKS


def contact_flags(sc):
    """只查碗的接触。手碰桌不是碗碰桌，允许手指交替承力。"""
    c = sc.obj.get_contacts(is_padded=True)
    a, b = (scene.cpu(c[k]) for k in ("link_a", "link_b"))
    valid = scene.cpu(c["valid_mask"]).astype(bool) & ((a == sc.obj_link) | (b == sc.obj_link))
    other = np.where(a == sc.obj_link, b, a)
    start, end = sc.table_links
    support = (other >= start) & (other < end)
    for stand in getattr(sc, "stand", ()):
        support |= (other >= stand.link_start) & (other < stand.link_end)
    fn = np.abs((scene.cpu(c["force_a"]) * scene.cpu(c["normal"])).sum(-1))
    fingers = {
        f: np.where(valid & (other == link.idx), fn, 0.0).sum(1) for f, link in sc.finger_link.items()
    }
    return (valid & support).any(1), fingers


def snapshot(sc, vertices, envs):
    centers, rotations = sc.object_pose()
    wrists, _ = sc.wrist_pose()
    support, fingers = contact_flags(sc)
    # object_pose 以包围盒中心为原点，info 中的网格已移到同一个原点。
    z_min = centers[:, 2] + (rotations[:, 2, :] @ vertices.T).min(axis=1)
    result = {}
    for e in envs:
        active = [name for name, fn in fingers.items() if fn[e] > 0.05]
        result[e] = dict(
            center_m=centers[e].tolist(),
            rotation=rotations[e].tolist(),
            wrist_m=wrists[e].tolist(),
            clearance_mm=float((z_min[e] - scene.TABLE_TOP_Z) * 1000),
            support=bool(support[e]),
            grip=bool(active),
            fingers=active,
        )
    return result


def summarize(close, start, trace):
    # start 是提起末的 t=0；随后 120 帧依次对应 1/60 秒至 2 秒。
    if len(trace) != PHASE_TICKS["hold"] or len(trace) != 2 * CONTROL_HZ:
        raise ValueError("保持阶段未记录完整两秒")
    frames = [start, *trace]
    gap = min(f["clearance_mm"] for f in frames)
    support = sum(f["support"] for f in trace)
    lost = sum(not f["grip"] for f in trace)
    end = trace[-1]
    return dict(
        held=bool(gap > 0 and not start["support"] and start["grip"] and not support and not lost),
        frames=len(trace),
        hz=CONTROL_HZ,
        min_clearance_mm=gap,
        support_frames=support,
        grip_lost_frames=lost,
        wrist_lift_mm=1000 * (end["wrist_m"][2] - close["wrist_m"][2]),
        center_lift_mm=1000 * (end["center_m"][2] - close["center_m"][2]),
        tilt_deg=float(np.rad2deg(np.arccos(np.clip(end["rotation"][2][2], -1.0, 1.0)))),
        close=close,
        start=start,
        trace=trace,
    )


@contextmanager
def record_hold():
    """在 record_contacts 之后进入。只采当前手型组，跳过 SimRunner 的占位环境。"""
    evaluate = F._evaluate_object

    def observed(oid, policy, lays, runner, seed, *args, **kwargs):
        sc = runner.sc
        run, step = runner.run, sc.step
        vertices = np.asarray(sc.info["mesh"].vertices, dtype=float)
        closed, starts, traces = {}, {}, {l["layout"]: [] for l in lays}
        active = ()

        def advance(*a, **kw):
            value = step(*a, **kw)
            if active:
                for e, frame in snapshot(sc, vertices, active).items():
                    traces[e].append(frame)
            return value

        def capture(plans, on_phase_end=None):
            def phase_end(fs, envs, phase):
                nonlocal active
                if phase == "close":
                    closed.update(snapshot(sc, vertices, envs))
                elif phase == "lift":
                    active = tuple(envs)
                    starts.update(snapshot(sc, vertices, envs))
                elif phase == "hold":
                    active = ()
                if on_phase_end is not None:
                    on_phase_end(fs, envs, phase)

            return run(plans, on_phase_end=phase_end)

        with patch.object(runner, "run", capture), patch.object(sc, "step", advance):
            rows = evaluate(oid, policy, lays, runner, seed, *args, **kwargs)
        for row in rows:
            e = row["layout"]
            row["hold_check"] = summarize(closed[e], starts[e], traces[e])
        return rows

    with patch.object(F, "_evaluate_object", observed):
        yield
