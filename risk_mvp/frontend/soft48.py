"""Task grasp-AG (5090): the 12 deformable objects of the 48-object split simulated with FEM, PoseCoder's current
grasp program (policies/agent_AC.py) placing the hand, success judged by deformation as SoftVTBench does.

Objects and material (docs/dataset_48_nominal_parameter_review_v9.json, the 'poisson_ratio' entries):
  E      softness.young_modulus_kPa      nu   softness.poisson_ratio      tau  softness.deformation_tolerance_tau_pct
  mass   mass_g.value (density = mass / mesh volume, as soft_grasp.py)    mu   friction_mu.value (FEM friction_mu)
  mesh   the four breads: configs/v1/objaverse_assets/<id> (soft_grasp's objaverse: shape); new_25..32: the model
         x5.py prepare wrote (<assets>/new_NN/google_16k/textured.obj), resurfaced on a voxel grid for TetGen.
Split: docs/dataset_48_split.json, group 'deformable' (8 train, 4 test).

Grasp: risk_mvp/soft_grasp.py (FEM object, force-controlled close -> lift 5 cm -> hold 1 s), with soft_e2e.py's
PoseCoder scene and task W3's rigid flow (descend to the wrist target; ring and little finger wait for the touch),
both used unchanged. Patched here at run time (soft_grasp.py, soft_e2e.py are not edited):
  - the plan is agent_AC's, and besides its finger set and wrist pose this also uses its open / closed hand
    (hand_open or aperture, hand_close) and its approach vector (soft_e2e uses the template hand and straight down);
  - force: the program's own, as task AF: agent_AC sets none, so the template default, index 1 N, middle 1 N,
    thumb 2 N (soft_grasp: thumb = index + middle).
  Not used: the plan's 'press' (soft_grasp always presses thumb, index and middle); a pinch plan (thumb and index
  only) cannot run in soft_grasp and is counted 'not run'.
Per object: SEEDS PoseCoder plans (observation noise seeds) x ENVS palm jitters (+-3 mm) = 24 grasps, one FEM batch
per seed. Outcome per grasp (as task W1): pre-touch (a finger touched before the close), broke (max deformation
d > tau), ok (held: three fingers touch at the end of the hold and lifted > 70 % of 5 cm), dropped.
d = 100 RMS(rigid-aligned node displacement) / bbox diagonal (%), against the shape settled on the table.

  python risk_mvp/frontend/soft48.py run --out $X [--objects ...]     (resumes per batch; then the table)
  python risk_mvp/frontend/soft48.py table --out $X
Writes <out>/<id>/seed<S>/{summary.json, posecoder_plan.json, grasp_*.npz, ...}, <out>/AG.txt, <out>/AG.json.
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

REVIEW = ROOT/'docs/dataset_48_nominal_parameter_review_v9.json'
SPLIT48 = ROOT/'docs/dataset_48_split.json'
POLICY = ROOT/'risk_mvp/frontend/policies/agent_AC.py'
SEEDS, ENVS, JITTER_MM = (7, 8, 9), 8, 3.
INDEX_N = 1.                                   # template default: index = middle = 1 N, thumb 2 N
BREADS = ('bread_cinnamon_roll', 'bread_braid', 'bread_kaiser', 'bread_sesame_ring')
OUTCOMES = ('ok', 'broke', 'dropped', 'pre-touch', 'not run')


def materials(path: Path = REVIEW) -> dict:
    """{id: dict(E_Pa, nu, tau_pct, mass_kg, mu)} for the objects with a poisson_ratio. Raises if a field is missing."""
    out = {}
    for o in json.loads(Path(path).read_text())['objects']:
        s = o.get('softness') or {}
        if 'poisson_ratio' not in s:
            continue
        try:
            out[o['id']] = dict(E_Pa=float(s['young_modulus_kPa'])*1e3, nu=float(s['poisson_ratio']),
                                tau_pct=float(s['deformation_tolerance_tau_pct']),
                                mass_kg=float(o['mass_g']['value'])/1e3, mu=float(o['friction_mu']['value']),
                                name=o.get('name', o['id']))
        except (KeyError, TypeError, ValueError) as e:
            raise SystemExit(f'{o["id"]}: incomplete material in {path}: {e}')
    return out


def split(path: Path = SPLIT48) -> dict:
    g = json.loads(Path(path).read_text())['groups']['deformable']
    return dict(train=[e['id'] for e in g['train']], test=[e['id'] for e in g['test']])


def shape_arg(oid: str) -> str:
    if oid in BREADS:
        return f'objaverse:{oid}'
    from risk_mvp import objects as O
    p = O.mesh_path(oid)
    if not p.exists():
        raise SystemExit(f'{p} missing: run x5.py prepare first (it writes the new objects\' models)')
    return f'mesh:{p}'


def offsets(oid: str, seed: int, n: int = ENVS):
    """soft_grasp's base offset (taken off again in soft_e2e.wrist_targets) + a palm jitter of +-JITTER_MM."""
    from risk_mvp.soft_grasp import TENNIS_OFFSET
    rng = np.random.default_rng([seed, sum(map(ord, oid))])
    return [(np.asarray(TENNIS_OFFSET)+rng.uniform(-1, 1, 3)*JITTER_MM/1000).tolist() for _ in range(n)]


# ---------------------------------------------------------------- inside one FEM batch (subprocess)
def patch_mesh(SG):
    """soft_grasp.object_mesh also reads 'mesh:<path>' (a z-up model, bottom at z = 0): narrow side along the grasp
    (x) as for the breads, resurfaced on a voxel grid (pitch 4 mm, coarser for big objects)."""
    real = SG.object_mesh

    def object_mesh(a):
        if not a.shape.startswith('mesh:'):
            return real(a)
        import trimesh
        m = trimesh.load(a.shape.split(':', 1)[1], force='mesh')
        if m.extents[0] > m.extents[1]:
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [0, 0, 1]))
        m.apply_scale(a.shape_scale)
        m = SG.voxel_resurface(m, max(.004, float(m.extents.max())/50))
        lo, hi = m.bounds
        m.apply_translation(-(lo+hi)/2)
        return m, float((hi-lo)[2]/2)
    SG.object_mesh = object_mesh


def full_plan(mesh, seed: int, policy_path: Path) -> dict:
    """agent_AC's validated plan for the mesh (as soft_e2e.posecoder_plan), all fields kept."""
    from risk_mvp.frontend import api, harness as H
    hull = np.asarray(mesh.convex_hull.vertices, float)
    obs = api.observe(np.zeros(3), hull, np.random.default_rng(seed), attempt=0)
    p, err = api.validate(H.load_policy(policy_path).plan(obs))
    if p is None:
        raise ValueError(f'PoseCoder plan rejected: {err}')
    return dict(p, offset=obs['center']+p['offset'])


def install(spec: dict):
    from risk_mvp import soft_grasp as SG
    from risk_mvp.frontend import soft_e2e as SE
    from risk_mvp.grasp import library as L
    from risk_mvp.grasp.episode import split_others
    patch_mesh(SG)
    soft_place = SG.SoftScene.place
    last = {}

    def posecoder_plan(mesh, seed=0, policy_path=None):
        p = full_plan(mesh, spec['seed'], Path(spec['policy']))
        last['plan'] = p
        if p['finger_set'] == 'pinch':
            raise ValueError('PoseCoder chose pinch: soft_grasp needs thumb, index and middle')
        return dict(finger_set=p['finger_set'], offset=np.asarray(p['offset']).tolist(), quat=p['quat'].tolist(),
                    approach=p['approach'].tolist(), aperture=p['aperture'], press=list(p['press']),
                    hand_open=None if p['hand_open'] is None else p['hand_open'].tolist(),
                    hand_close=None if p['hand_close'] is None else p['hand_close'].tolist(),
                    extent_mm=(1000*mesh.extents).round(1).tolist())
    SE.posecoder_plan = posecoder_plan
    SE.install_posecoder(seed=spec['seed'], flow='rigid')
    Base = SG.SoftScene                                     # soft_e2e's PoseCoderScene

    class PlanScene(Base):
        def __init__(self, a, E, offs):
            super().__init__(a, E, offs)
            p = last['plan']
            fs = p['finger_set']
            if p['hand_open'] is not None:
                self.open_h = np.asarray(p['hand_open'], float)
            elif p['aperture'] > 0:
                self.open_h = np.asarray(L.open_posture(fs, p['aperture']), float)
            if p['hand_close'] is not None:
                self.closed_h = np.asarray(p['hand_close'], float)
            flex = [c for f in SE.FINGERS for c in self.cols[f]]
            others = [k for k in range(6, 18) if k not in flex]
            self.aux = split_others(self.names, others, self.open_h, self.closed_h)[0]
            self.aux_goal = self.closed_h[[k-6 for k in self.aux]]
            self.approach = np.asarray(p['approach'], float)

        def place(self):                                    # soft_e2e's rigid flow, along the plan's approach
            soft_place(self)
            q_al = self.target[:, :6].copy()
            q_pre = self.ik(self.align+self.approach)
            q = self.target.copy()
            q[:, :6] = q_pre
            self.robot.set_dofs_position(self.io(q), self.idx, zero_velocity=True)
            self.target = q.copy()
            for i in range(1, SE.DESCEND_TICKS+1):
                t = self.target.copy()
                t[:, :6] = q_pre+SE.smoothstep(i, SE.DESCEND_TICKS)*(q_al-q_pre)
                self.step(t)
    SG.SoftScene = PlanScene
    real = SG.run
    SG.run = lambda a, E, offs: real(a, E, [np.asarray(o, float) for o in spec['offsets']])
    return SG


def cmd_batch(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    SG = install(spec)
    sys.argv = ['soft_grasp.py', *spec['args']]
    SG.main()


# ---------------------------------------------------------------- driver
def batch_dir(out: Path, oid: str, seed: int) -> Path:
    return out/oid/f'seed{seed}'


def run_batch(out: Path, oid: str, seed: int, mat: dict, render: bool, policy: Path):
    d = batch_dir(out, oid, seed)
    if (d/'summary.json').exists():
        print(f'=== {oid} seed {seed}: done, skipped', flush=True)
        return
    d.mkdir(parents=True, exist_ok=True)
    offs = offsets(oid, seed)
    args = ['--shape', shape_arg(oid), '--E', f'{mat["E_Pa"]:.1f}', '--nu', str(mat['nu']),
            '--mass-kg', f'{mat["mass_kg"]:.4f}', '--mu', str(mat['mu']), '--tau-pct', str(mat['tau_pct']),
            '--grid', '0', '--force-sweep', *[f'{INDEX_N:.3f}']*len(offs), '--out', str(d)]
    spec = dict(object=oid, seed=seed, policy=str(policy), offsets=offs, material=mat,
                args=args+([] if render else ['--no-render']))
    (d/'spec.json').write_text(json.dumps(spec, indent=1)+'\n')
    print(f'=== {oid} seed {seed}', flush=True)
    with open(d/'batch.log', 'w') as log:
        r = subprocess.run([sys.executable, __file__, 'batch', str(d/'spec.json')], stdout=log,
                           stderr=subprocess.STDOUT)
    if r.returncode or not (d/'summary.json').exists():
        print(f'    failed ({r.returncode}), see {d}/batch.log', flush=True)


def cmd_run(a):
    mats = materials(a.review)
    sp = split()
    objs = a.objects or sp['train']+sp['test']
    miss = [o for o in objs if o not in mats]
    if miss:
        raise SystemExit(f'no v9 material for {miss}')
    a.out.mkdir(parents=True, exist_ok=True)
    for o in objs:
        for i, s in enumerate(a.seeds):
            run_batch(a.out, o, s, mats[o], render=(i == 0), policy=a.policy)
    cmd_table(a)


def outcome(e: dict, tau: float) -> str:
    if e['pre_touch']:
        return 'pre-touch'
    if e['d_peak_pct'] > tau:
        return 'broke'
    return 'ok' if e['success'] else 'dropped'


def collect(out: Path, seeds, mats: dict, objs) -> list:
    rows = []
    for o in objs:
        for s in seeds:
            d = batch_dir(out, o, s)
            base = dict(object=o, name=mats[o]['name'], seed=s, tau_pct=mats[o]['tau_pct'])
            S = json.loads((d/'summary.json').read_text()) if (d/'summary.json').exists() else None
            runs = S['runs'] if S else []
            if not runs or 'error' in runs[0]:
                why = runs[0]['error'][:160] if runs else 'no summary.json'
                rows += [dict(base, env=k, outcome='not run', reason=why) for k in range(ENVS)]
                continue
            plan = json.loads((d/'posecoder_plan.json').read_text()) if (d/'posecoder_plan.json').exists() else {}
            for e in runs[0]['envs']:
                rows.append(dict(base, env=e['env'], finger_set=plan.get('finger_set'), outcome=outcome(e, base['tau_pct']),
                                 d_max_pct=round(e['d_peak_pct'], 3), lifted_mm=round(e['lifted_mm'], 1),
                                 hold_fn_N=e['hold_fn_N'], mass_g=runs[0].get('mass_g')))
    return rows


def shares(rows) -> str:
    n = len(rows)
    if not n:
        return 'no grasps'
    c = {k: sum(r['outcome'] == k for r in rows) for k in OUTCOMES}
    return f'{n:4d} grasps  ok {100*c["ok"]/n:3.0f}%  ' + '  '.join(f'{k} {100*c[k]/n:3.0f}%' for k in OUTCOMES[1:])


def cmd_table(a):
    mats = materials(a.review)
    sp = split()
    rows = collect(a.out, a.seeds, mats, sp['train']+sp['test'])
    a.out.mkdir(parents=True, exist_ok=True)
    lines = [f'task grasp-AG: 12 deformable objects, FEM (v9 E / nu / tau), PoseCoder {a.policy.name}, '
             f'template force (thumb 2, index 1, middle 1 N); {len(a.seeds)} plans x {ENVS} jitters each', '']
    for part in ('train', 'test'):
        lines.append(f'--- {part}')
        for o in sp[part]:
            r = [x for x in rows if x['object'] == o]
            fs = sorted({x.get('finger_set') or '-' for x in r})
            dmax = max((x['d_max_pct'] for x in r if 'd_max_pct' in x), default=float('nan'))
            lines.append(f'{o:20s} {mats[o]["name"]:8s} tau {mats[o]["tau_pct"]:4.1f}%  d_max {dmax:6.2f}%  '
                         f'{"/".join(fs):12s} {shares(r)}')
        lines.append(f'{part.upper():29s} {"":30s} {shares([x for x in rows if x["object"] in sp[part]])}')
        lines.append('')
    nr = [x for x in rows if x['outcome'] == 'not run']
    if nr:
        lines.append('not run: ' + '; '.join(sorted({f'{x["object"]} seed {x["seed"]}: {x["reason"]}' for x in nr})))
    txt = '\n'.join(lines)
    print(txt)
    (a.out/'AG.txt').write_text(txt+'\n')
    (a.out/'AG.json').write_text(json.dumps(rows, indent=1)+'\n')


def main():
    if sys.argv[1:2] == ['batch']:
        return cmd_batch(sys.argv[2])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'table'):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/frontend_AG')
        s.add_argument('--review', type=Path, default=REVIEW)
        s.add_argument('--policy', type=Path, default=POLICY)
        s.add_argument('--seeds', type=int, nargs='*', default=list(SEEDS))
        if name == 'run':
            s.add_argument('--objects', nargs='*', default=None, help='default: all 12 (train, then test)')
    a = ap.parse_args()
    (cmd_run if a.cmd == 'run' else cmd_table)(a)


if __name__ == '__main__':
    main()
