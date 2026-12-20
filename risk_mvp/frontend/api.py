"""What a frontend policy sees and what it returns. Locked: the agent edits only risk_mvp/frontend/policy.py.

A policy is a Python file with two functions:

    plan(obs)            -> dict   the first attempt
    retry(obs, report)   -> dict | None   called after a failed attempt that left the object where it was
                                          (see harness.RETRYABLE); None gives up on this layout

obs (only what a real robot could measure; nothing about the object's identity, mass or friction):
    center   (3,)  measured object centre in the world (bounding-box centre), metres; noise: 3 mm in x, y, 2 mm in z
    points   (n,3) points on the object's convex hull relative to the measured centre, world orientation; each
                   with 1.5 mm noise (a stand-in for a depth camera's point cloud)
    height   float measured height (max - min of points[:, 2])
    attempt  int   0 for plan(), 1, 2 for retries (each attempt measures again, with new noise)

A plan (dict):
    finger_set  'pinch' | 'tripod' | 'wrap'   (library.FINGER_SETS: the fingers that press and their template)
    offset      (3,) wrist target relative to the MEASURED centre, world frame, metres
    quat        (4,) wrist orientation, w x y z (normalised by the harness)
    approach    (3,) optional: pre-grasp point minus the wrist target (default (0, 0, 0.12): straight down)
    forces      optional dict finger -> normal force to hold with, N (default: the finger set's targets)
    aperture    optional float in [0, 1], how far the hand opens before the grasp (task grasp-Z): 0 (default) is the
                template's open hand, 1 the widest (library.open_posture: fingers straight, thumb swung out). A wider
                hand clears larger objects but takes longer to close (the close phase gets the extra time).
    Free hand (task grasp-AA), all optional; the finger set's template stays the default and the starting point
    (hand_template(finger_set, aperture) gives these fields for the template):
    hand_open   (12,) the open hand during the approach, rad, joint order HAND_JOINTS, limits HAND_LOWER / HAND_UPPER
                (replaces aperture: give one of the two). The close phase gets extra time when a joint opens wider
                than the template's open hand, as with aperture.
    hand_close  (12,) close goals: a pressing finger's two flexion joints close toward this at 0.4 rad/s until the
                finger touches, then force control takes over (default: the joint's upper limit); every other joint
                goes to it at the close start, except non-pressing flexion joints that close further than they opened,
                which wait until every pressing finger touches (as the wrap's ring and little finger); default: the
                template's closed hand (close_goals(finger_set, press)).
    press       the fingers under force control: 'thumb' and one or both of 'index', 'middle' (default: the finger
                set's). Only their distal links count as touching; forces are given to them.
    risk_mvp/frontend/kin.py checks a plan against the measured points without simulating (hand kinematics from the
    robot model): which links would touch the object or the table on the way in and while closing.

report (to retry): the failed attempt's named outcome and measurements, see harness.attempt_report.

The episode is risk_mvp/grasp/episode.run_grasp_episode: approach to the pre-grasp point with the hand open,
descend to the wrist target, close under force control until every pressing finger touches, lift 5 cm, hold 2 s.

Helpers a policy may import from here: library_pose (the grasp library's pose for one primitive, computed from the
measured points), support_half_width, yaw_mat, axis_mat, axis_quat, quat_mul, FINGER_SETS.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from risk_mvp.grasp.library import (FINGER_SETS, HAND_JOINTS, HAND_LOWER, HAND_UPPER, PRESS_FINGERS,  # noqa: F401
                                    Primitive, axis_mat, axis_quat, close_goals, hand_template, open_posture,
                                    palm_pose, press_targets, quat_mul, support_half_width, yaw_mat)

CENTER_NOISE_M = np.array([.003, .003, .002])
POINT_NOISE_M = .0015
MAX_POINTS = 256
# limits of a plan (a real arm's safe envelope around the object)
MAX_OFFSET_M = .25
APPROACH_DEFAULT = np.array([0., 0., .12])
APPROACH_MIN_M, APPROACH_MAX_M, APPROACH_MIN_UP_M = .03, .20, .02
FORCE_MIN_N, FORCE_MAX_N = .3, 4.
APERTURE_MIN, APERTURE_MAX = 0., 1.
HAND_TOL_RAD = 1e-3               # hand_open / hand_close may overshoot a joint limit by this much (then clipped)


def observe(true_center, hull_world, rng: np.random.Generator, attempt: int = 0) -> dict:
    """One noisy measurement. hull_world: convex-hull points relative to the TRUE centre, world orientation."""
    hull_world = np.asarray(hull_world, float)
    if len(hull_world) > MAX_POINTS:
        hull_world = hull_world[np.sort(rng.choice(len(hull_world), MAX_POINTS, replace=False))]
    c_meas = np.asarray(true_center, float)+rng.normal(0, CENTER_NOISE_M)
    pts = hull_world+np.asarray(true_center, float)-c_meas+rng.normal(0, POINT_NOISE_M, hull_world.shape)
    return dict(center=c_meas, points=pts, height=float(np.ptp(pts[:, 2])), attempt=int(attempt))


def library_pose(obs: dict, finger_set: str, yaw: int = 0, tilt: int = 0, height: str = 'M') -> dict:
    """The grasp library's primitive (finger set, yaw about the vertical through the centre, tilt about the grasp
    axis, height L/M/H) as a plan, from the measured points. yaw and tilt in degrees (any value, not only the
    library's)."""
    pose = palm_pose(Primitive(finger_set, yaw, tilt, height), obs['points'])
    return dict(finger_set=finger_set, offset=pose['offset'], quat=pose['quat'])


def validate(plan, *, enforce_force_limits=True) -> tuple[Optional[dict], Optional[str]]:
    """(normalised plan, None) or (None, reason)."""
    if not isinstance(plan, dict):
        return None, f'plan is {type(plan).__name__}, not dict'
    fs = plan.get('finger_set')
    if fs not in FINGER_SETS:
        return None, f'finger_set {fs!r} not in {list(FINGER_SETS)}'
    try:
        off = np.asarray(plan['offset'], float).reshape(3)
        q = np.asarray(plan['quat'], float).reshape(4)
        app = np.asarray(plan.get('approach', APPROACH_DEFAULT), float).reshape(3)
    except Exception as e:                                    # noqa: BLE001
        return None, f'bad array: {e}'
    if not (np.all(np.isfinite(off)) and np.all(np.isfinite(q)) and np.all(np.isfinite(app))):
        return None, 'non-finite value'
    if np.linalg.norm(off) > MAX_OFFSET_M:
        return None, f'offset {np.linalg.norm(off):.3f} m > {MAX_OFFSET_M}'
    if np.linalg.norm(q) < 1e-6:
        return None, 'zero quaternion'
    na = np.linalg.norm(app)
    if not (APPROACH_MIN_M <= na <= APPROACH_MAX_M) or app[2] < APPROACH_MIN_UP_M:
        return None, f'approach {app.round(3).tolist()} outside [{APPROACH_MIN_M}, {APPROACH_MAX_M}] m or below ' \
                     f'{APPROACH_MIN_UP_M} m up'
    press = plan.get('press')
    if press is None:
        press = tuple(FINGER_SETS[fs]['fingers'])
    else:
        try:
            press = tuple(str(f) for f in press)
        except TypeError:
            return None, f'press {press!r} is not a list of fingers'
        if (len(set(press)) != len(press) or not set(press) <= set(PRESS_FINGERS) or 'thumb' not in press
                or len(press) < 2):
            return None, f'press {list(press)}: thumb and at least one of index, middle, no repeats'
        press = tuple(f for f in PRESS_FINGERS if f in press)
    forces = press_targets(fs, press)
    for f, v in dict(plan.get('forces') or {}).items():
        if f not in forces:
            return None, f'force for {f!r}, not a pressing finger ({list(press)})'
        if not np.isfinite(float(v)) or float(v) < 0:
            return None, f'invalid normal force {f}={v}'
        if enforce_force_limits and not (FORCE_MIN_N <= float(v) <= FORCE_MAX_N):
            return None, f'force {f}={v} outside [{FORCE_MIN_N}, {FORCE_MAX_N}] N'
        forces[f] = float(v)
    try:
        ap = float(plan.get('aperture', 0.) or 0.)
    except (TypeError, ValueError):
        return None, f"aperture {plan.get('aperture')!r} is not a number"
    if not (np.isfinite(ap) and APERTURE_MIN <= ap <= APERTURE_MAX):
        return None, f'aperture {ap} outside [{APERTURE_MIN}, {APERTURE_MAX}]'
    hand = {}
    for key in ('hand_open', 'hand_close'):
        if plan.get(key) is None:
            hand[key] = None
            continue
        try:
            h = np.asarray(plan[key], float).reshape(12)
        except Exception as e:                                # noqa: BLE001
            return None, f'{key}: {e}'
        if not np.all(np.isfinite(h)):
            return None, f'{key}: non-finite value'
        bad = (h < HAND_LOWER-HAND_TOL_RAD) | (h > HAND_UPPER+HAND_TOL_RAD)
        if bad.any():
            j = int(np.flatnonzero(bad)[0])
            return None, f'{key}[{j}] ({HAND_JOINTS[j]}) = {h[j]:.3f} outside [{HAND_LOWER[j]}, {HAND_UPPER[j]}] rad'
        hand[key] = np.clip(h, HAND_LOWER, HAND_UPPER)
    if hand['hand_open'] is not None and ap > 0:
        return None, 'give hand_open or aperture, not both'
    return dict(finger_set=fs, offset=off, quat=q/np.linalg.norm(q), approach=app, forces=forces, aperture=ap,
                press=press, **hand), None
