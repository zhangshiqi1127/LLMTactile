"""Estimate command tracking and fingertip compliance on separate rigid references."""

from collections import defaultdict
from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np
import pyarrow.parquet as pq

from risk_mvp.real.hand_kinematics import HandKinematics

from .assets import digest
from .compliance import LAYOUT, probe_window, ramps
from .motion import HAND_JOINTS
from .records import INBOX, apply_review, assignments, load, read, scan


@dataclass
class Signals:
    ep: object
    summary: dict
    cmd: np.ndarray
    current: np.ndarray | None


def records(folder, p):
    """Use the same reviewed time span as the source reconstruction."""
    meta = read(INBOX / p["name"] / "object.json")
    if (
        meta["mass_g"] is None
        or abs(meta["mass_g"] * 0.001 - p["measured_mass_kg"]) > 1e-7
        or meta["body_type"]
        != ("soft" if p["estimated"]["model"] == "fem" else "rigid")
    ):
        raise ValueError(f"{p['name']} 的物体配置有变化，请重新运行 batch")
    rows = assignments(*scan(update=False), p["name"], p["split"])
    for row, s in zip(rows, p["episodes"], strict=True):
        ep = load(*row)
        if (
            digest(ep.path) != s["sha256"]
            or digest(ep.path.parents[2] / "meta/info.json") != s["metadata_sha256"]
        ):
            raise ValueError(f"{folder} 记录或元数据有变化")
        if s.get("review"):
            apply_review(ep, s["review"], s["sha256"])
        meta = row[-1]["features"]
        action = meta.get("action", {}).get("names", [])
        commands = [f"hand_joint_{j}.pos" for j in range(12)]
        if ep.joints is None or not set(commands) <= set(action):
            continue
        names = meta["observation.state"]["names"]
        keys = [f"hand_joint_{j}.current" for j in range(12)]
        table = pq.read_table(ep.path, columns=["action", "observation.state"])
        u = np.asarray(table[0].to_pylist())[
            : len(ep.t), [action.index(k) for k in commands]
        ]
        current = None
        if set(keys) <= set(names):
            current = (
                np.asarray(table[1].to_pylist())[
                    : len(ep.t), [names.index(k) for k in keys]
                ]
                * 0.001
            )
            if not np.isfinite(current).all():
                current = None
        if not np.isfinite(u).all():
            raise ValueError("手指指令含非有限值")
        yield Signals(ep, s, u, current)


def features(u, i=None):
    """Causal finite impulse response. Current is a recorded load proxy, not torque."""

    def prev(x, k):
        return x[np.maximum(0, np.arange(len(x)) - k)]

    inputs = [np.ones_like(u), u, prev(u, 1), prev(u, 2), prev(u, 3)]
    if i is not None:
        inputs.extend([i, prev(i, 1), prev(i, 2), np.tanh(30 * i)])
    return np.stack(inputs, axis=-1)


def train_mask(s):
    mask = np.ones(len(s.ep.t), bool)
    for e in s.summary["actions"]:
        if e["partition"] == "check":
            mask[max(e["frame_start"] - 3, 0) : e["frame_end"] + 4] = False
    return mask


def regression(signals, with_current):
    rows = []
    for s in signals:
        if with_current and s.current is None:
            continue
        mask = train_mask(s)
        if mask.any():
            x = features(s.cmd, s.current if with_current else None)
            rows.append((x[mask], s.ep.joints[mask]))
    if not rows:
        return None
    x = np.concatenate([u for u, y in rows])
    y = np.concatenate([y for u, y in rows])
    reg = np.eye(x.shape[-1]) * 0.01
    return [
        np.linalg.solve(a.T @ a + reg, a.T @ b).tolist()
        for a, b in zip(x.transpose(1, 0, 2), y.T, strict=True)
    ]


def command_changes(cmd):
    """Signed command excursions and one-step history across the hand."""
    delta = cmd - cmd[:1]
    previous = delta[np.maximum(0, np.arange(len(delta)) - 1)]
    return np.c_[delta, abs(delta), delta - previous]


def onset_regression(signals):
    """Learn joint coupling under load, anchored at first touch. Equal weight per grip."""
    rows = []
    for s in signals:
        mask = train_mask(s)
        for event in s.summary["actions"]:
            if event["kind"] != "grasp" or event["partition"] != "fit":
                continue
            a = event["frame_start"]
            b = min(
                len(mask), event["frame_end"] + 1 + round(s.summary["rate_hz"] * 0.45)
            )
            if b - a < 10 or not mask[a]:
                continue
            sel = mask[a:b]
            x = command_changes(s.cmd[a:b])[sel]
            y = (s.ep.joints[a:b] - s.ep.joints[a])[sel]
            rows.append((x / np.sqrt(len(x)), y / np.sqrt(len(x))))
    if not rows:
        return None
    x, y = (np.concatenate(v) for v in zip(*rows, strict=True))
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 0.01, x.T @ y).tolist()


def joint_limits():
    limits = ElementTree.parse(LAYOUT.with_name("ur7e_xhand.urdf"))
    bounds = [limits.find(f"joint[@name='{key}']/limit") for key in HAND_JOINTS]
    lo, hi = [[float(x.get(k)) for x in bounds] for k in ["lower", "upper"]]
    return lo, hi


def anchored(cmd, initial, weights):
    return np.clip(initial + command_changes(cmd) @ weights, *joint_limits())


def predict(s, model):
    lo, hi = joint_limits()
    out = {"raw": s.cmd}
    for label in ("delay", "feedback"):
        if model[label] is None or (label == "feedback" and s.current is None):
            continue
        x = features(s.cmd, s.current if label == "feedback" else None)
        out[label] = np.clip(np.einsum("ijk,jk->ij", x, model[label]), lo, hi)
    return out


def pad_probes(s):
    """One high-excursion monotonic loading ramp per reference grip."""
    kin = HandKinematics()
    layout = read(LAYOUT)
    if s.ep.pressure is None:
        return
    for e in s.summary["actions"]:
        if e["kind"] != "grasp" or e["partition"] != "fit":
            continue
        choices = []
        for pair in ([0, 1], [0, 2]):
            for window in ramps(s.ep, e, pair):
                p = probe_window(s.ep, kin, layout, pair, window, 0.035, None)
                if not p or p["force_rise_N"] < 1:
                    continue
                f = (np.array(p["sensor_z_N"]) ** (2 / 3)).sum(1)
                gap = np.array(p["gap_mm"])
                coeff = -np.polyfit(f, gap, 1)[0]
                if coeff > 0:
                    choices.append(
                        {
                            "group": e["group"],
                            "frames": [window.start, window.stop - 1],
                            "coef": float(coeff),
                            "rise_N": p["force_rise_N"],
                        }
                    )
        if choices:
            yield max(choices, key=lambda v: v["rise_N"])


def footprints(s):
    """Pressure-weighted RMS distance about the centroid, in millimeters."""
    if s.ep.pressure is None:
        return
    from .motion import lift_paths

    layout = read(LAYOUT)
    for g in lift_paths(s.ep, s.summary):
        if g["event"]["partition"] != "fit":
            continue
        sl = slice(g["a"], g["b"])
        for j in g["pair"]:
            xyz = np.array(layout[j]["positions_link_m"]) * 1000
            w = s.ep.pressure[sl, j]
            good = (
                (s.ep.touch[sl, j, 2] > 0.2) & ~s.ep.saturated[sl, j] & (w.sum(1) > 1)
            )
            w = w[good] / w[good].sum(1, keepdims=True)
            yield from np.sqrt((w * ((xyz - (w @ xyz)[:, None, :]) ** 2).sum(2)).sum(1))


def calibrate(refs):
    if any(
        p["split"] != "fit" or p["estimated"]["model"] != "rigid" for path, p in refs
    ):
        raise ValueError("标定仅限开发集刚体")
    signals = []
    probes = []
    groups = defaultdict(list)
    widths = defaultdict(list)
    for folder, p in refs:
        for s in records(folder, p):
            signals.append(s)
            widths[p["name"]].extend(footprints(s))
            for rec in pad_probes(s):
                rec["name"] = p["name"]
                groups[p["name"]].append(rec["coef"])
                probes.append(rec)
    if len(groups) < 2:
        raise ValueError("至少需要两件刚体提供合格的双指加载段")
    values = [np.median(xs) for xs in groups.values()]
    medians = {k: float(np.median(x)) for k, x in widths.items() if x}
    if not medians:
        raise ValueError("没有可用于估计接触范围的指腹数据")
    return {
        "footprint_mm": medians,
        "patch": float(np.median(list(medians.values())) * 0.001),
        "sources": [p["name"] for _, p in refs],
        "delay": regression(signals, False),
        "anchored": onset_regression(signals),
        "feedback": regression(signals, True),
        "pad": float(np.median(values)),
        "pad_span": [float(min(values)), float(max(values))],
        "probes": probes,
    }


def evaluate(s, model):
    active = np.max(s.ep.touch[:, :2, 2], axis=1) >= 0.2
    if not active.any():
        return None
    return {
        k: float(np.mean(np.abs(q[active, :6] - s.ep.joints[active, :6])))
        for k, q in predict(s, model).items()
    }
