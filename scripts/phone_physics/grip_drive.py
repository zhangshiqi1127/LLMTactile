"""Contact-aware command replay. No target encoder/current/tactile samples after onset.

Estimate unloaded finger motion from the zero-current response of the rigid
reference fit. Translate blocked joint travel to an effort proxy using the
Jacobian of the separation between the two pressure arrays. This is a reduced
actuator model, not a torque calibration or a feedback policy.
"""

from collections import defaultdict
from functools import lru_cache
from xml.etree import ElementTree

import numpy as np

from .hand_response import HAND_JOINTS, features, joint_limits
from .motion import LAYOUT, transforms
from .records import read


@lru_cache(maxsize=1)
def geometry():
    urdf = ElementTree.parse(LAYOUT.with_name("ur7e_xhand.urdf"))
    parents = {j.find("child").get("link"): j for j in urdf.findall("joint")}
    return parents, read(LAYOUT)


def pads(q, pair, arm=None):
    parents, layout = geometry()
    state = np.c_[np.zeros((len(q), 6)) if arm is None else arm, q]
    xyz = []
    for i in pair:
        rot, p = transforms(state, layout[i]["link_name"], parents)
        xyz.append(
            np.asarray(layout[i]["positions_link_m"]) @ rot.transpose(0, 2, 1)
            + p[:, None]
        )
    return np.ascontiguousarray(np.stack(xyz, axis=1))


def aperture(q, pair):
    """Local closest taxel gap [mm] and 12 joint partials [mm/rad]."""
    parents, layout = geometry()
    cloud = 1000 * pads(q, pair)
    rows = np.arange(len(q))
    a, b = cloud[:, 0], cloud[:, 1]
    x = b.mean(1)
    for _ in range(3):
        y = a[rows, ((a - x[:, None]) ** 2).sum(-1).argmin(1)]
        x = b[rows, ((b - y[:, None]) ** 2).sum(-1).argmin(1)]
    norm = np.linalg.norm(x - y, axis=1)
    n = (x - y) / np.maximum(norm[:, None], 0.001)
    grad = np.zeros((len(q), 12))
    state = np.c_[np.zeros((len(q), 6)), q]
    for f, pt, normal in zip(pair, [y, x], [-n, n], strict=True):
        link = layout[f]["link_name"]
        while link != "right_hand_link":
            joint = parents[link]
            if joint.get("type") != "fixed":
                col = HAND_JOINTS.index(joint.get("name"))
                rot, t = transforms(state, link, parents)
                axis = rot @ np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                velocity = np.cross(axis, pt - t * 1000)
                grad[:, col] = (velocity * normal).sum(1)
            link = joint.find("parent").get("link")
    return norm, grad


def unloaded(cmd, model):
    # No currents from the target episode, even during held-out evaluation.
    if model.get("feedback") is None:
        x = features(cmd)
        weights = model["delay"]
    else:
        x = features(cmd, np.zeros_like(cmd))
        weights = model["feedback"]
    return np.clip(np.einsum("ijk,jk->ij", x, weights), *joint_limits())


def travel(q, free, pair):
    gap, j = aperture(q, pair)
    return gap, (j * (q - free)).sum(1)


def reference_gain(signals, model):
    """Estimate an effective N/mm drive gain, giving each rigid object one vote."""
    by_name = defaultdict(list)
    for name, s in signals:
        unblocked = unloaded(s.cmd, model)
        for v in s.summary["actions"]:
            if v["kind"] != "grasp" or v["partition"] != "fit":
                continue
            a, b = v["frame_start"], v["frame_end"] + 1
            if b - a < 10:
                continue
            pair = [0, 1 + int(np.argmax(s.ep.touch[a:b, 1:3, 2].sum(0)))]
            force = s.ep.touch[a:b, pair, 2]
            good = ~s.ep.saturated[a:b, pair].any(1) & (force.min(1) > 0.15)
            if good.sum() < 6:
                continue
            _, d = travel(s.ep.joints[a:b], unblocked[a:b], pair)
            good &= d > 1
            if good.sum() >= 6:
                by_name[name].extend((force.mean(1)[good] / d[good]).tolist())
    votes = {name: float(np.median(x)) for name, x in by_name.items()}
    if len(votes) < 2:
        raise ValueError("驱动标定缺少独立刚体加载记录")
    return {"gain_N_mm": float(np.median(list(votes.values()))), "rigid_votes": votes}


def command_path(
    anchored_q,
    free,
    pair,
    first_load,
    coefficient,
    gain,
    projection,
    opening,
    time,
    lag_s,
    release_gain,
):
    """Single linearized least-norm update, with a smooth return to free motion.

    The only target force input is the initial two-finger preload. Overtravel
    predicts compression relative to first touch. The update cannot pull
    the object, which remains a free body in the rollout.
    """
    _, delta = travel(anchored_q, free, pair)
    initial = float(np.mean(first_load))
    load = initial + gain * (delta - delta[0])
    release = np.clip(-load * release_gain, 0, 1)
    q = anchored_q + (free - anchored_q) * release[:, None]
    gap, j = aperture(q, pair)
    target = gap[0] - 2 * coefficient * (
        np.maximum(0, load) ** (2 / 3) - initial ** (2 / 3)
    )
    d = (
        (target - gap)
        * np.where(target < gap, projection * opening, projection)
        * (1 - release)
    )
    q = q + j * (d / np.maximum(1, (j * j).sum(1)))[:, None]
    if lag_s > 0:
        # Stable first-order tracking at the actual irregular sample times.
        decay = np.exp(-np.diff(time) / lag_s)
        for i, w in enumerate(decay, 1):
            q[i] += w * (q[i - 1] - q[i])
    return np.clip(q, *joint_limits())


def effort(q, free, pair, settings):
    _, delta = travel(q, free, pair)
    return settings["reserve_N"] + settings["gain_N_mm"] * settings[
        "gain_ratio"
    ] * np.maximum(0.0, delta)


def attach(c, prior_coeff, settings):
    pair = c.meta["pair"]
    q = command_path(
        c.angles["anchored"][:, 6:],
        c.free,
        pair,
        c.load[0],
        prior_coeff,
        settings["gain_N_mm"],
        settings["projection"],
        settings["opening"],
        c.time,
        settings["lag_s"],
        settings["release_gain"],
    )
    arm = c.angles["measured"][:, :6]
    c.angles["governed"] = np.c_[arm, q]
    c.paths["governed"] = pads(q, pair, arm)
