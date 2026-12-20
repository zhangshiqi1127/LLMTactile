"""Task soft-A (5090): the 3 phone soft objects (phone15.SOFT_IDS: kitchen sponge, mini bread, squeeze toy) grasped
in FEM by PoseCoder (agent_AO) with the forces each force method chose in the rigid runs, damage judged by
deformation (user, 2026-12-20: d > 10 %, phone15.SOFT_TAU_PCT).

What is used, unchanged, from the soft pastry tasks (W1-W3; soft_grasp.py and soft_e2e.py are patched here, not edited):
  scene / judge  soft_grasp.py: FEM object (linear corotated), force-controlled close -> lift 5 cm -> hold 1 s;
                 d = 100 RMS(rigid-aligned node displacement) / rest bbox diagonal (%), against the shape settled on
                 the table; broken if max d > tau. Held = every force finger touching at the end, lifted > 70 % of 5 cm,
                 no touch before the close.
  pose / flow    soft_e2e.install_posecoder with flow 'rigid' (task W3): PoseCoder plans from the object's noisy
                 surface points, its finger set's template, the hand descends from 12 cm, the wrap's ring and little
                 finger close after the force fingers touch.
What is new:
  object         the mesh phone15 prepare wrote (<ASSETS>/<sid>/google_16k/textured.obj, its resting pose), re-surfaced
                 for TetGen (soft_grasp.voxel_resurface, 4 mm); E, nu, density from the manifest (dataset_release/51).
  2 fingers      soft_grasp is written for thumb / index / middle; PoseCoder pinches with thumb + index (the sponge in
                 task AO). Its finger list is narrowed to the plan's force fingers. soft_grasp sets thumb = middle +
                 index and index = middle x index factor; for a pinch the middle goal is unused and thumb should equal
                 index, so middle = T / 100 and factor 99 (index 0.99 T, thumb T).
  forces         per env one thumb target T (index = middle = T / 2 with 3 fingers, as task W2; index = T with 2):
                   sweep        T = 0.5, 1, 2, 4, 8 N (where does d pass 10 %, from what force is it held)
                   <method>     T = the median thumb force of that object in the rigid run of the method (censor-D
                                eval: grade_table, translator, astra_x4), REPS envs each (palm jitter +-3 mm).
                 The forces are replayed: the force module ran in the rigid simulation, not on the FEM object.

  python risk_mvp/frontend/soft_phone.py run --rigid outputs/risk_mvp/censor_D/eval --out outputs/risk_mvp/soft_A
  python risk_mvp/frontend/soft_phone.py table --out outputs/risk_mvp/soft_A
Writes <out>/<sid>/{spec.json, summary.json, posecoder_plan.json, frames_*.png}, <out>/<sid>.log, <out>/soft_A.{txt,json}.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

POLICY = ROOT/'risk_mvp/frontend/policies/agent_AO.py'
SWEEP_N = (.5, 1., 2., 4., 8.)
METHODS = ('grade_table', 'translator', 'astra_x4')
REPS = 3
JITTER_MM = 3.
PINCH_SPLIT = 100.          # 2 fingers: middle = T / PINCH_SPLIT, index factor PINCH_SPLIT - 1
RESURFACE_M = .004


def material(sid: str, manifest: Path = None) -> dict:
    """E (Pa), nu, rho (kg/m^3), mass_g of a phone object from the manifest."""
    from risk_mvp.frontend import phone15 as P
    e = P.phone_objects(manifest or P.MANIFEST)[sid]
    for o in json.loads(Path(manifest or P.MANIFEST).read_text())['objects']:
        if o['id'] == e['dataset_id']:
            p = o['parameters']
            return dict(E=1000*float(p['young_modulus_kPa']['value']), nu=float(p['poisson_ratio']['value']),
                        rho=float(p['density_kg_m3']['value']), mass_g=e['mass_g'], tau_pct=P.SOFT_TAU_PCT[sid])
    raise KeyError(sid)


def mesh_file(sid: str) -> Path:
    from risk_mvp import objects as O
    return Path(O.ASSETS)/sid/'google_16k'/'textured.obj'


def fingers_of(plan_finger_set: str) -> tuple:
    from risk_mvp.grasp import library as L
    return tuple(L.FINGER_SETS[plan_finger_set]['fingers'])


def sweep_args(thumb_N, n_fingers: int):
    """soft_grasp's --force-sweep (middle) and --index-factors for per-env thumb targets."""
    T = np.asarray(thumb_N, float)
    if n_fingers == 2:
        return (T/PINCH_SPLIT).tolist(), [PINCH_SPLIT-1]*len(T)
    return (T/2).tolist(), [1.]*len(T)


def goals(middle, factor, n_fingers: int) -> dict:
    """The per-finger goals soft_grasp derives (thumb = middle + index, index = middle x factor)."""
    m, f = np.asarray(middle, float), np.asarray(factor, float)
    g = dict(thumb=m+m*f, index=m*f)
    if n_fingers == 3:
        g['middle'] = m
    return g


def rigid_thumb(run_dir: Path, sid: str):
    """Median thumb force of sid's attempts that touched in a rigid run (results.json): the force module's final
    force if it ran, else the force used. None if the run or the object is missing."""
    p = Path(run_dir)/'results.json'
    if not p.exists():
        return None
    f = []
    for r in json.loads(p.read_text())['records']:
        if r['object'] != sid:
            continue
        for a in r['attempts']:
            if not a.get('touch', True) or a.get('outcome') == 'never_touched':
                continue
            fm = a.get('force_module') or {}
            src = fm.get('final_forces') or a.get('forces_used') or {}
            if 'thumb' in src:
                f.append(float(src['thumb']))
    return float(np.median(f)) if f else None


def env_list(rigid: Path, sid: str, reps: int = REPS) -> list:
    """[(label, thumb N)]: the sweep, then each method's rigid thumb force reps times."""
    out = [(f'sweep {t:g} N', float(t)) for t in SWEEP_N]
    for m in METHODS:
        t = rigid_thumb(Path(rigid)/f'{m}_train', sid)
        if t is not None:
            out += [(m, t)]*reps
    return out


# ---------------------------------------------------------------- inside the FEM process
def install(sid: str, policy: Path = POLICY):
    """soft_grasp with the phone object's mesh and PoseCoder (soft_e2e.install_posecoder, flow 'rigid') at any of
    its finger sets."""
    import trimesh
    from risk_mvp import soft_grasp as SG
    from risk_mvp.frontend import soft_e2e as E
    real_mesh, real_plan = SG.object_mesh, E.posecoder_plan

    def object_mesh(a):
        if not a.shape.startswith('phone:'):
            return real_mesh(a)
        m = trimesh.load(mesh_file(a.shape.split(':', 1)[1]), force='mesh')
        m = SG.voxel_resurface(m, RESURFACE_M)
        lo, hi = m.bounds
        m.apply_translation(-(lo+hi)/2)
        return m, float((hi-lo)[2]/2)

    def posecoder_plan(mesh, seed=0, policy_path=None):
        return real_plan(mesh, seed, policy)

    SG.object_mesh, E.posecoder_plan = object_mesh, posecoder_plan
    E.install_posecoder(flow='rigid')
    base = SG.SoftScene

    class AnyFingers(base):
        def __init__(self, a, Em, offsets):
            m, _ = SG.object_mesh(a)
            fs = fingers_of(E.posecoder_plan(m, 0)['finger_set'])
            SG.FINGERS = E.FINGERS = fs              # soft_grasp's loops and install_posecoder's check
            print('force fingers', fs, flush=True)
            self.n_force = len(fs)
            super().__init__(a, Em, offsets)

        def step(self, target):
            out = super().step(target)
            if self.n_force == 2:                    # install_posecoder waits for all 3 pad columns before the
                self.pair_n[:, 2] = self.pair_n[:, :2].min(1)    # other fingers close: the 3rd mirrors the pinch
            return out

    SG.SoftScene = AnyFingers
    return SG


def cmd_batch(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    SG = install(spec['sid'])
    sys.argv = ['soft_grasp.py', *spec['args']]
    SG.main()


# ---------------------------------------------------------------- driver
def plan_fingers(sid: str) -> int:
    """Number of force fingers PoseCoder chooses on sid (CPU, no simulation)."""
    import trimesh
    from risk_mvp import soft_grasp as SG
    from risk_mvp.frontend import soft_e2e as E
    m = SG.voxel_resurface(trimesh.load(mesh_file(sid), force='mesh'), RESURFACE_M)
    lo, hi = m.bounds
    m.apply_translation(-(lo+hi)/2)
    return len(fingers_of(E.posecoder_plan(m, 0, POLICY)['finger_set']))


def cmd_run(a):
    from risk_mvp.frontend import phone15 as P
    P.install()
    a.out.mkdir(parents=True, exist_ok=True)
    for sid in a.objects:
        d = a.out/sid
        if (d/'summary.json').exists():
            print(f'=== {sid}: done, skipped', flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        mat = material(sid)
        envs = env_list(a.rigid, sid, a.reps)
        nf = plan_fingers(sid)
        mid, fac = sweep_args([t for _, t in envs], nf)
        args = ['--shape', f'phone:{sid}', '--E', f'{mat["E"]:.1f}', '--nu', str(mat['nu']), '--rho', f'{mat["rho"]:.3f}',
                '--tau-pct', str(mat['tau_pct']), '--grid', '0', '--jitter-mm', str(JITTER_MM), '--seed', '0',
                '--force-sweep', *[f'{x:.5f}' for x in mid], '--index-factors', *[f'{x:g}' for x in fac],
                '--out', str(d)]
        spec = dict(sid=sid, material=mat, n_fingers=nf, envs=[dict(label=l, thumb_N=t) for l, t in envs], args=args)
        (d/'spec.json').write_text(json.dumps(spec, indent=1)+'\n')
        print(f'=== {sid}: {nf} fingers, {len(envs)} envs, E {mat["E"]:.0f} Pa, tau {mat["tau_pct"]} %', flush=True)
        with open(a.out/f'{sid}.log', 'w') as log:
            r = subprocess.run([sys.executable, __file__, 'batch', str(d/'spec.json')], stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            print(f'    failed ({r.returncode}), see {a.out}/{sid}.log', flush=True)
    cmd_table(a)


def cmd_table(a):
    rows, lines = [], ['FEM soft objects, damage = deformation d > tau (10 %); forces replayed from the rigid runs',
                       f"{'object':16s} {'env':16s} {'thumb N':>7s} {'hold N':>16s} {'lift mm':>7s} {'d_max %':>7s}  outcome"]
    for sid in a.objects:
        d = a.out/sid
        if not (d/'summary.json').exists():
            lines.append(f'{sid:16s} no result')
            continue
        spec = json.loads((d/'spec.json').read_text())
        run = json.loads((d/'summary.json').read_text())['runs'][0]
        if 'error' in run:
            lines.append(f'{sid:16s} ERROR {run["error"][:100]}')
            continue
        tau = spec['material']['tau_pct']
        for env, e in zip(spec['envs'], run['envs']):
            broke = e['d_peak_pct'] > tau
            out = 'pre-touch' if e['pre_touch'] else 'broke' if broke else 'ok' if e['success'] else 'dropped'
            rows.append(dict(object=sid, env=env['label'], thumb_N=round(env['thumb_N'], 3), n_fingers=spec['n_fingers'],
                             held=bool(e['success']), broke=broke, outcome=out, d_max_pct=round(e['d_peak_pct'], 3),
                             tau_pct=tau, lifted_mm=round(e['lifted_mm'], 1), hold_fn_N=e['hold_fn_N'],
                             mass_g=run.get('mass_g'), mass_g_manifest=spec['material']['mass_g']))
            lines.append(f"{sid:16s} {env['label']:16s} {env['thumb_N']:7.2f} {str(np.round(e['hold_fn_N'], 2)):>16s} "
                         f"{e['lifted_mm']:7.1f} {e['d_peak_pct']:7.2f}  {out}")
    lines.append('\nper method (envs: ok / broke / dropped):')
    for m in METHODS:
        x = [r for r in rows if r['env'] == m]
        if x:
            lines.append(f"{m:12s} {len(x):3d}: " + ' / '.join(str(sum(r['outcome'] == k for r in x))
                                                            for k in ('ok', 'broke', 'dropped')))
    txt = '\n'.join(lines)
    print(txt)
    (a.out/'soft_A.txt').write_text(txt+'\n')
    (a.out/'soft_A.json').write_text(json.dumps(rows, indent=1)+'\n')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'batch':
        return cmd_batch(sys.argv[2])
    from risk_mvp.frontend import phone15 as P
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'table'):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/soft_A')
        s.add_argument('--objects', nargs='*', default=list(P.SOFT_IDS))
        s.add_argument('--rigid', type=Path, default=ROOT/'outputs/risk_mvp/censor_D/eval',
                       help='censor-D eval dir (<method>_train/results.json)')
        s.add_argument('--reps', type=int, default=REPS)
    a = ap.parse_args()
    dict(run=cmd_run, table=cmd_table)[a.cmd](a)


if __name__ == '__main__':
    main()
