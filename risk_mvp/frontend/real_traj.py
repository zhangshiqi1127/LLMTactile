"""The joint trajectory of a PoseCoder plan for the real robot, checked in simulation first.

Input: the plan.json of depth_obs.py real (the observation from the real depth images, agent_AC's plan, both in the
simulation world, which the camera poses share with the robot). The object is rebuilt in simulation as the convex
hull of that observation (the shape PoseCoder planned on), at the observed place, yaw 0, with the given mass and
friction, and the plan runs through the grasp evaluation's own episode (harness.SimRunner, hold 'plan': the program's
own force, the template's thumb 2 N, index / middle 1 N for agent_AC). Every 60 Hz control target (6 arm + 12 hand
joints, the order of GraspScene.names) and the measured joints are recorded, with the phase boundaries (approach,
descend, close, lift, hold: phase_start marks where each phase's end left off).

Checks (any failing -> status 'rejected', nothing to send to the robot):
  held in simulation (harness.outcome_of == 'held'); IK error of the pre-grasp and grasp pose <= IK_MAX_M; no finger
  touch before the close; table contact force before the close <= TABLE_MAX_N; arm joint speed of the targets
  <= ARM_MAX_RAD_S (as recorded; --slow scales the time of approach / descend / lift for the robot).
The close is force-controlled in simulation: its hand targets are the simulation's, on the hull at the simulated
friction. On the real robot the close has to stop on the fingertip forces (XHand), not replay these positions.

  python risk_mvp/frontend/real_traj.py --plan OUT/plan.json --mass-g 57 --out OUT/traj
Writes <out>/traj.npz (targets, q, t, names, phase_start), report.json, hull.obj.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

IK_MAX_M = .005
TABLE_MAX_N = 1.
ARM_MAX_RAD_S = 1.
MU_DEFAULT = .8
DT = 1/60


def hull_mesh(points):
    """Convex hull of the observation points (about its centre), as a trimesh."""
    import trimesh
    return trimesh.convex.convex_hull(np.asarray(points, float))


def register_hull(points, mass_kg: float):
    """objects.CATALOG entry + <assets>/<id>/google_16k/textured.obj for the hull (this process only)."""
    from risk_mvp import objects as O
    pts = np.asarray(points, float).round(5)
    oid = 'real_obs_'+hashlib.md5(pts.tobytes()).hexdigest()[:10]
    p = O.mesh_path(oid)
    p.parent.mkdir(parents=True, exist_ok=True)
    hull_mesh(pts).export(p)
    O.CATALOG[oid] = dict(category='sturdy', mass_kg=float(mass_kg), cue='crease', group='real',
                          conditions=('plain',), mass_mode='catalog')
    return oid, p


def arm_speed(targets, phases, dt=DT):
    """Max |d target / dt| of the arm joints per phase (rad/s). phases: real_traj's markers, ('start', 0) then
    ('after_X', i) where phase X ends; the ticks after the last marker are 'rest'."""
    v = np.abs(np.diff(np.asarray(targets, float)[:, :6], axis=0))/dt
    out = {}
    bounds = [s for _, s in phases]+[len(targets)]
    names = [n.removeprefix('after_') for n, _ in phases[1:]]+['rest']
    for name, s, e in zip(names, bounds[:-1], bounds[1:]):
        seg = v[max(s-1, 0):max(e-1, s)]
        if name != 'rest' or len(seg):
            out[name] = float(seg.max()) if len(seg) else 0.
    return out


def checks(row: dict, outcome: str, speed: dict) -> dict:
    return dict(held=outcome == 'held',
                ik=max(row.get('ik_err_pre', 0.), row.get('ik_err_align', 0.)) <= IK_MAX_M,
                no_pre_touch=not row.get('pre_touch', False),
                table=row.get('table_N_before_close', 0.) <= TABLE_MAX_N,
                arm_speed=max(speed.values(), default=0.) <= ARM_MAX_RAD_S)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', type=Path, required=True, help='plan.json of depth_obs.py real')
    ap.add_argument('--obs', type=Path, default=None, help='obs.npz (default: next to plan.json)')
    ap.add_argument('--mass-g', type=float, required=True, help='the object\'s weighed mass')
    ap.add_argument('--mu', type=float, default=MU_DEFAULT, help='object-hand friction in simulation')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args(argv)
    from risk_mvp.frontend import api, harness as H
    from risk_mvp.scene import OBJECT_XY
    P = json.loads(a.plan.read_text())
    if 'plan' not in P:
        raise SystemExit(f'{a.plan} has no plan: {P.get("error")}')
    o = np.load(a.obs or a.plan.parent/'obs.npz')
    centre, pts = np.asarray(o['center'], float), np.asarray(o['points'], float)
    p, err = api.validate(P['plan'])
    if p is None:
        raise SystemExit(f'plan invalid: {err}')
    p['center_meas'] = centre
    a.out.mkdir(parents=True, exist_ok=True)
    oid, mesh = register_hull(pts, a.mass_g/1000)
    hull_mesh(pts).export(a.out/'hull.obj')
    lay = dict(layout=0, yaw_deg=0., shift_xy=centre[:2]-np.asarray(OBJECT_XY, float), mu=float(a.mu),
               mass_factor=1., threshold_N=float('inf'))
    runner = H.SimRunner(oid, [lay], backend=a.backend, hold='plan')
    sc = runner.sc
    rec_t, rec_q, phases = [], [], [('start', 0)]
    real_step = sc.step

    def step(target, ticks=1):
        real_step(target, ticks)
        q = sc.q()[0]
        for _ in range(ticks):
            rec_t.append(sc.target[0].copy())
            rec_q.append(q.copy())
    sc.step = step

    def on_phase_end(fs, envs, phase):
        phases.append((f'after_{phase}', len(rec_t)))
    rows = runner.run({0: p}, on_phase_end=on_phase_end)
    row = rows[0]
    outcome = H.outcome_of(row)
    T = np.asarray(rec_t)
    speed = arm_speed(T, phases)
    ok = checks(row, outcome, speed)
    np.savez_compressed(a.out/'traj.npz', targets=T, q=np.asarray(rec_q), t=np.arange(len(T))*DT,
                        names=np.asarray(sc.names), phase_names=np.asarray([n for n, _ in phases]),
                        phase_start=np.asarray([s for _, s in phases]))
    keep = ('ik_err_pre', 'ik_err_align', 'pre_touch', 'table_N_before_close', 'first_loss', 'all_touch_s',
            'approach_shift_mm', 'close_shift_mm', 'lift_mm')
    rep = dict(status='ok' if all(ok.values()) else 'rejected', checks=ok, outcome=outcome, plan=str(a.plan),
               object=oid, mass_g=a.mass_g, mu=a.mu, observed_centre=centre.tolist(), ticks=len(T), dt=DT,
               phases=phases, arm_speed_rad_s=speed, start_q=T[0].tolist() if len(T) else None,
               row={k: (row[k].item() if hasattr(row.get(k), 'item') else row.get(k)) for k in keep if k in row},
               note='close targets are the simulation\'s force-controlled ones: on the robot stop on fingertip force')
    (a.out/'report.json').write_text(json.dumps(rep, indent=1, default=float)+'\n')
    print(json.dumps(dict(status=rep['status'], outcome=outcome, checks=ok, arm_speed=speed), default=float), flush=True)


if __name__ == '__main__':
    main()
