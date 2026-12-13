"""Astra baselines on the old split's 17 objects (11 rigid + 6 soft pastries), task grasp-AE (5090).

Two rows next to the main end-to-end table (PoseCoder + ForceBelief / HandPrior), same instances, 6 grasps in a row:
  A  astra_all    Astra looks at the object and picks a grasp from the grasp library (grasp/vlm_select.py, variant
                  dims, finger sets tripod / wrap: module B needs thumb, index and middle); force = Astra's own
  B  astra_force  PoseCoder's grasp (the main table's snapshots / plan); force = Astra's own
Astra's force: the middle (geometric mean) of the object's safe fingertip force range [lo, hi] Astra gave
(labels.json 'object'.'safe_force_N', the median over its repeats) -> thumb; index = middle = thumb / 2 (the fixed
row's 2:1:1). Used directly, every grasp: no allocator, no update.
  rigid: the risk line's labels (outputs/risk_mvp/vlm_cues/labels.json, as for the prior / bayes rows; each
         instance's own variant). The allocator run_trial builds is wrapped (like e2e.py's fixed).
  soft:  Astra is asked about the pastries here (soft_appearance.py photos + vlm_query.py --hints, 3 repeats, into
         OUT/vlm_soft; vlm_soft/labels.json of the risk line is not touched). soft_e2e.decide is wrapped.
A's grasp: Astra's answers (3 repeats x its top 3) ranked by votes (3 / 2 / 1 per rank). Rigid: as e2e.py snap,
8 layouts, the first whose thumb, index and middle all touch after the close; Astra's primitive is chosen with the
object unturned and turned with each layout (yaw + layout yaw). If no layout touches, Astra's next choice (up to
3). No snapshot -> the object counts as all failed (outcome no_grasp). Soft: the top choice at the pastry, as
PoseCoder's plan in soft_e2e (noisy points, flow rigid). Nothing of risk-line or locked files is edited.

  python risk_mvp/frontend/astra_baseline.py grasp-render --out OUT        # rigid photos (Genesis)
  python risk_mvp/frontend/astra_baseline.py grasp-ask --out OUT           # Astra picks grasps (rigid + pastries)
  python risk_mvp/frontend/astra_baseline.py soft-labels --out OUT         # Astra's force range for the pastries
  python risk_mvp/frontend/astra_baseline.py snap --out OUT                # A's rigid snapshots
  python risk_mvp/frontend/astra_baseline.py seq --snapshots S --out OUT/seq_X   # rigid, method astra_force
  python risk_mvp/frontend/astra_baseline.py soft --grasp {posecoder,astra} --out OUT/soft_X [--pastries ...]
  python risk_mvp/frontend/astra_baseline.py table --out OUT
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.frontend import e2e  # noqa: E402

RIGID = tuple(o for o in e2e.OBJECTS if o != 'paper_cup')     # the main table's 11 (paper cup: no PoseCoder snapshot)
PASTRIES = ('001', '002', '003', '005', '010', '011')
SETS = ('tripod', 'wrap')
METHOD = 'astra_force'
RIGID_LABELS = ROOT/'outputs/risk_mvp/vlm_cues/labels.json'
SOFT_IMAGES = 'soft_appearance'


# ---------------------------------------------------------------- Astra's force
def astra_thumb(vlm_object: dict) -> float:
    """Thumb force (N): the geometric middle of Astra's safe fingertip force range."""
    lo, hi = sorted(float(x) for x in vlm_object['safe_force_N'][:2])
    return float(np.sqrt(max(lo, 1e-3)*max(hi, 1e-3)))


def astra_forces(vlm_object: dict) -> dict:
    t = astra_thumb(vlm_object)
    return dict(thumb=t, index=t/2, middle=t/2)


class AstraAllocator:
    def __init__(self, forces):
        self.forces = dict(forces)

    def solve(self, **kw):
        return dict(finger_normal=dict(self.forces), feasible=True, eq_slack=0., risk_slack=0.)


def install_rigid():
    """mode 'astra_force' in eval_seq: the instance's Astra force, constant. eval_seq builds its envs as
    [(instance, method) for instance for method], so env e is instance e // (E / instances); run_trial's mode string
    carries the forces to the allocator ('astra_force:<thumb>')."""
    from risk_mvp import collect as C, episode as EP
    if getattr(EP, '_astra_baseline', False):
        return
    e2e.install_fixed()
    cur = {}
    real_plan, real_trial, real_alloc = C.plan_object, EP.run_trial, EP.Allocator

    def plan_object(*args, **kw):
        out = real_plan(*args, **kw)
        cur['inst'] = out[0]
        return out

    def run_trial(sc, snap, part, modes, *args, **kw):
        if any(m == METHOD for m in modes):
            inst = cur['inst']
            per = len(modes)//len(inst)
            assert per*len(inst) == len(modes), (len(modes), len(inst))
            modes = [f'{METHOD}:{astra_thumb(inst[e//per]["vlm_object"]):.6f}' if m == METHOD else m
                     for e, m in enumerate(modes)]
        return real_trial(sc, snap, part, modes, *args, **kw)

    def make(contacts, n_regions, mode='risk', **kw):
        if isinstance(mode, str) and mode.startswith(METHOD+':'):
            t = float(mode.split(':')[1])
            return AstraAllocator(dict(thumb=t, index=t/2, middle=t/2))
        return real_alloc(contacts, n_regions, mode=mode, **kw)
    C.plan_object, EP.run_trial, EP.Allocator = plan_object, run_trial, make
    EP._astra_baseline = True


def soft_labels(out: Path) -> dict:
    p = out/'vlm_soft'/'labels.json'
    if not p.exists():
        raise SystemExit(f'{p} missing: run soft-labels first')
    return json.loads(p.read_text())


def soft_thumb(labels: dict, P: str) -> float:
    lab = labels.get(f'pastry{P}/plain') or {}
    if not (lab.get('object') or {}).get('safe_force_N'):
        raise KeyError(f'no Astra force range for pastry{P} in the labels')
    return astra_thumb(lab['object'])


# ---------------------------------------------------------------- Astra's grasp
def ranked(answers) -> list:
    """Primitive ids ranked by votes over the repeats (3 / 2 / 1 for rank 1 / 2 / 3; ties: first seen)."""
    score, first = Counter(), {}
    for r in answers:
        for k, p in enumerate(r[:3]):
            score[p] += 3-k
            first.setdefault(p, len(first))
    return sorted(score, key=lambda p: (-score[p], first[p]))


def choices_of(out: Path, oid: str) -> list:
    ch = json.loads((out/'grasp_vlm'/'choices.json').read_text())
    return ranked(ch.get(f'{oid}@0', {}).get('dims', []))


def library_plan(obs, prim_id: str, yaw_offset: float = 0.):
    from risk_mvp.frontend.api import library_pose
    from risk_mvp.grasp import library as L
    p = L.parse_pid(prim_id)
    return library_pose(obs, p.finger_set, p.yaw+yaw_offset, p.tilt, p.height)


def vlm_args(out: Path, ids, extra=()):
    return [sys.executable, str(ROOT/'risk_mvp/grasp/vlm_select.py'), '--out', str(out/'grasp_vlm'),
            '--objects', *ids, '--placements', '0', '--sets', *SETS, '--variants', 'dims', '--repeats', '3', *extra]


def cmd_grasp_render(a):
    """Rigid photos (the pastries' come from soft-labels' soft_appearance render)."""
    v = vlm_args(a.out, RIGID)
    subprocess.run([*v[:2], 'render', *v[2:], '--backend', a.backend], check=True)


def install_pastry_cases(out: Path):
    """vlm_select's cases / photos for the pastries: their simulation mesh (soft_grasp.object_mesh, bbox centre at
    the origin) and soft_appearance's 4-view photo."""
    from risk_mvp.grasp import library as L, vlm_select as VS
    from risk_mvp import objects as O
    import trimesh
    real_cases, real_dl = VS.cases, O.download

    def mesh_of(oid):
        m = trimesh.load(out/SOFT_IMAGES/'meshes'/oid/'textured.obj', force='mesh')
        v = np.asarray(m.convex_hull.vertices, float)
        return v-(v.min(0)+v.max(0))/2

    def cases(ids, placements):
        soft = [i for i in ids if i.startswith('pastry')]
        res = real_cases([i for i in ids if i not in soft], placements)
        for oid in soft:
            for p in placements:
                res.append((oid, int(p), L.world_verts(mesh_of(oid), p)))
        return res
    VS.cases = cases

    def download(ids=None, *k, **kw):
        rigid = [i for i in (ids or []) if not str(i).startswith('pastry')]
        return real_dl(rigid, *k, **kw) if rigid else None
    O.download = download
    (out/'grasp_vlm'/'photos').mkdir(parents=True, exist_ok=True)
    for P in PASTRIES:
        src = out/SOFT_IMAGES/f'pastry{P}_plain.png'
        if src.exists():
            shutil.copy(src, out/'grasp_vlm'/'photos'/f'pastry{P}.png')


def cmd_grasp_ask(a):
    """Astra picks grasps for the 11 rigid objects and the 6 pastries (run soft-labels first: pastry photos)."""
    from risk_mvp.grasp import vlm_select as VS
    install_pastry_cases(a.out)
    v = vlm_args(a.out, [*RIGID, *[f'pastry{P}' for P in PASTRIES]])
    sys.argv = [v[1], 'ask', *v[2:]]
    VS.main()


def cmd_soft_labels(a):
    """Astra's force range for the pastries, as the risk line asks it (soft_appearance + vlm_query --hints)."""
    py = sys.executable
    ids = [f'pastry{P}' for P in PASTRIES]
    subprocess.run([py, str(ROOT/'risk_mvp/soft_appearance.py'), '--out', str(a.out/SOFT_IMAGES), '--objects', *ids,
                    '--backend', a.backend], check=True)
    if a.render_only:
        return
    subprocess.run([py, str(ROOT/'risk_mvp/vlm_query.py'), '--images', str(a.out/SOFT_IMAGES),
                    '--out', str(a.out/'vlm_soft'), '--objects', *ids, '--variants', 'plain',
                    '--hints', str(ROOT/'configs/v1/softvt_vlm_hints.json'), '--repeats', '3'], check=True)
    lab = soft_labels(a.out)
    for P in PASTRIES:
        o = (lab.get(f'pastry{P}/plain') or {}).get('object') or {}
        print(f'pastry{P}: safe {o.get("safe_force_N")} N -> thumb {soft_thumb(lab, P) if o.get("safe_force_N") else "-"}')


def cmd_snap(a):
    """e2e.py snap with Astra's library grasp instead of PoseCoder's program."""
    from risk_mvp.appearance import canonical_partition
    from risk_mvp.frontend import api, harness as H
    from risk_mvp.grasp import library as L
    snaps = a.out/'snapshots_astra'
    snaps.mkdir(parents=True, exist_ok=True)
    summary = {}
    for oid in a.objects:
        split = 'train' if oid in H.SPLITS['train'] else 'holdout' if oid in H.SPLITS['holdout'] else 'extra'
        seed = H.SPLIT_SEED[split]
        risk_snap = json.loads((a.risk_snapshots/f'{oid}.json').read_text())
        part, pinfo = canonical_partition(oid, a.risk_snapshots)
        cands = choices_of(a.out, oid)[:3]
        tried, chosen = [], None
        for rank, pid in enumerate(cands):
            lays = H.layouts(oid, a.layouts, seed)
            runner = H.SimRunner(oid, lays, backend=a.backend, hold='plan')
            plans = {}
            for l in lays:
                e = l['layout']
                obs = api.observe(runner.centers[e], L.world_verts(runner.hull, l['yaw_deg']),
                                  H.rng_for(seed, oid, e, 'obs', 0), attempt=0)
                p, err = api.validate(library_plan(obs, pid, l['yaw_deg']))
                if p is not None:
                    p['center_meas'] = obs['center']
                    plans[e] = p
            caps = {}

            def hook(fs, envs, phase):
                if phase == 'close':
                    caps[fs] = (envs, e2e.capture(runner.sc))
            rows = runner.run(plans, on_phase_end=hook)
            for e in sorted(plans):
                fs = plans[e]['finger_set']
                envs, cap = caps.get(fs, ([], None))
                if cap is None or e not in envs or rows[e].get('pre_touch'):
                    continue
                if all(cap['touch'][f][e] for f in e2e.FINGERS):
                    chosen = e2e.snapshot_from(cap, e, oid, risk_snap, part, fs, e)
                    chosen.update(source=f'Astra library grasp {pid} (rank {rank+1})', primitive=pid,
                                  module_a_outcome_at_plan_force=H.outcome_of(rows[e]),
                                  partition_fingerprint=pinfo['fingerprint'])
                    break
            tried.append(dict(primitive=pid, valid_plans=len(plans),
                              outcomes=[H.outcome_of(rows[e]) for e in sorted(plans)]))
            del runner
            if chosen is not None:
                break
        if chosen is None:
            summary[oid] = dict(error='no Astra choice ended the close with thumb, index and middle touching',
                                choices=cands, tried=tried)
        else:
            (snaps/f'{oid}.json').write_text(json.dumps(chosen, indent=1)+'\n')
            summary[oid] = dict(primitive=chosen['primitive'], layout=chosen['layout'], tried=tried,
                                regions={f: chosen['contacts'][f]['region'] for f in e2e.FINGERS})
        print(oid, json.dumps(summary[oid]), flush=True)
        (snaps/'summary.json').write_text(json.dumps(summary, indent=1)+'\n')
    print('WROTE', snaps)


def cmd_seq(a, rest):
    install_rigid()
    objs = [o for o in a.objects if (a.snapshots/f'{o}.json').exists()]
    missing = sorted(set(a.objects)-set(objs))
    if missing:
        print('no snapshot (counted as failed in table):', missing, flush=True)
    sys.argv = ['e2e.py', 'seq', '--snapshots', str(a.snapshots), '--out', str(a.out), '--methods', METHOD,
                '--objects', *objs, '--instances', str(a.instances), '--grasps', str(a.grasps),
                '--strength', 'glass=10,30', 'porcelain=15,40', *rest]
    e2e.main()


# ---------------------------------------------------------------- soft
def astra_soft_plan(out: Path, P: str):
    """soft_e2e.posecoder_plan's format, from Astra's top library choice for the pastry."""
    from risk_mvp.frontend import api
    pid = choices_of(out, f'pastry{P}')[0]

    def plan(mesh, seed=0, policy_path=None):
        hull = np.asarray(mesh.convex_hull.vertices, float)
        obs = api.observe(np.zeros(3), hull, np.random.default_rng(seed), attempt=0)
        p, err = api.validate(library_plan(obs, pid))
        if p is None:
            raise ValueError(f'Astra plan {pid} rejected: {err}')
        return dict(finger_set=p['finger_set'], offset=(obs['center']+p['offset']).tolist(), quat=p['quat'].tolist(),
                    height_mm=round(1000*obs['height'], 1), extent_mm=(1000*mesh.extents).round(1).tolist(),
                    primitive=pid, source='Astra library grasp')
    return plan


def cmd_soft_batch(spec_path, out, P):
    from risk_mvp.frontend import soft_e2e as SE
    SE.posecoder_plan = astra_soft_plan(Path(out), P)
    SE.cmd_batch(spec_path)


def install_soft(a):
    from risk_mvp.frontend import soft_e2e as SE
    labels = soft_labels(a.base)
    real_decide = SE.decide

    def decide(method, P, tact, rows, ens):
        return soft_thumb(labels, P) if method == METHOD else real_decide(method, P, tact, rows, ens)
    SE.decide = decide
    if a.grasp == 'astra':
        def run_batch(d, P, index_N, offsets, render, log, flow='soft'):
            d.mkdir(parents=True, exist_ok=True)
            spec = dict(offsets=[list(map(float, o)) for o in offsets], flow=flow,
                        args=['--shape', f'softvt:soft_pastry{P}', '--softvt', f'pastry{P}', '--grid', '0',
                              '--force-sweep', *[f'{f:.4f}' for f in index_N], '--out', str(d)]
                        + ([] if render else ['--no-render']))
            (d/'spec.json').write_text(json.dumps(spec, indent=1)+'\n')
            if not (d/'summary.json').exists():
                with open(log, 'a') as fh:
                    subprocess.run([sys.executable, __file__, 'soft-batch', str(d/'spec.json'), str(a.base), P],
                                   stdout=fh, stderr=subprocess.STDOUT)
            S = json.loads((d/'summary.json').read_text())
            r = S['runs'][0]
            if 'error' in r:
                raise RuntimeError(f'{d}: {r["error"]}')
            return r, dict(np.load(next(d.glob('grasp_E*.npz')), allow_pickle=True))
        SE.run_batch = run_batch
    return SE


def cmd_soft(a):
    SE = install_soft(a)
    a.out.mkdir(parents=True, exist_ok=True)
    a.methods, a.flow = [METHOD], 'rigid'
    for P in a.pastries:
        print(f'=== pastry{P} ({a.grasp} grasp), thumb {soft_thumb(soft_labels(a.base), P):.3f} N', flush=True)
        try:
            SE.run_pastry_w2(a, P, None)
        except Exception as exc:                          # noqa: BLE001
            import traceback
            print(f'    pastry{P} failed: {exc}', flush=True)
            (a.out/f'pastry{P}_error.txt').write_text(traceback.format_exc())
    SE.cmd_w2_table(a)


# ---------------------------------------------------------------- table
def rigid_rows(seq: Path, objects, grasps: int, instances: int):
    rows = []
    p = seq/'episodes.jsonl'
    if p.exists():
        rows = [json.loads(l) for l in open(p) if l.strip()]
    have = {r['object'] for r in rows}
    for o in objects:
        if o not in have:
            rows += [dict(object=o, instance=i, grasp=g, success=False, broke=False, dropped=False, no_grasp=True)
                     for i in range(instances) for g in range(grasps)]
    return rows


def soft_rows(d: Path, pastries, grasps: int, instances: int):
    rows = []
    for P in pastries:
        p = d/f'pastry{P}'/'w2_state.json'
        got = json.loads(p.read_text())['grasps'] if p.exists() else []
        if not got:
            got = [dict(pastry=P, grasp=g, instance=i, outcome='no_grasp', broke=False)
                   for i in range(instances) for g in range(grasps)]
        rows += [dict(object=f'pastry{P}', instance=r['instance'], grasp=r['grasp'], success=r['outcome'] == 'ok',
                      broke=bool(r['broke']), dropped=r['outcome'] == 'dropped', no_grasp=r['outcome'] == 'no_grasp')
                 for r in got]
    return rows


def stats(rows, G):
    f = lambda k, rr: float(np.mean([r[k] for r in rr])) if rr else float('nan')    # noqa: E731
    return dict(n=len(rows), success=f('success', rows), broke=f('broke', rows), dropped=f('dropped', rows),
                no_grasp=float(np.mean([r.get('no_grasp', False) for r in rows])) if rows else float('nan'),
                by_grasp=[f('success', [r for r in rows if r['grasp'] == g]) for g in range(G)],
                by_object={o: f('success', [r for r in rows if r['object'] == o])
                           for o in dict.fromkeys(r['object'] for r in rows)})


def cmd_table(a):
    out = {}
    for row, rig, soft in (('A astra_all', a.out/'seq_A', a.out/'soft_A'), ('B astra_force', a.out/'seq_B', a.out/'soft_B')):
        R = rigid_rows(rig, RIGID, a.grasps, 8)
        S = soft_rows(soft, PASTRIES, a.grasps, 4)
        out[row] = dict(all=stats(R+S, a.grasps), rigid=stats(R, a.grasps), soft=stats(S, a.grasps))
    pct = lambda v: f'{100*v:3.0f}%'     # noqa: E731
    lines = ['Astra baselines, old split 17 objects (11 rigid x 8 inst + 6 pastries x 4 inst) x 6 grasps',
             f'{"row":14s} {"ok":>5s} {"broke":>6s} {"drop":>5s} {"nograsp":>8s}  1st->6th   rigid  soft']
    for k, v in out.items():
        d = v['all']
        lines.append(f'{k:14s} {pct(d["success"])} {pct(d["broke"]):>6s} {pct(d["dropped"])} {pct(d["no_grasp"]):>8s}  '
                     f'{pct(d["by_grasp"][0])}->{pct(d["by_grasp"][-1])}  {pct(v["rigid"]["success"])}  {pct(v["soft"]["success"])}')
    lines.append('\nper object (success):')
    for o in [*RIGID, *[f'pastry{P}' for P in PASTRIES]]:
        lines.append(f'  {o:22s} ' + '  '.join(f'{k.split()[0]} {pct(v["all"]["by_object"].get(o, float("nan")))}'
                                             for k, v in out.items()))
    snap = a.out/'snapshots_astra'/'summary.json'
    if snap.exists():
        lines.append('\nA rigid grasps (Astra primitive / no snapshot):')
        for o, s in json.loads(snap.read_text()).items():
            lines.append(f'  {o:22s} {s.get("primitive", "NONE: "+str(s.get("choices")))}')
    txt = '\n'.join(lines)
    print(txt)
    (a.out/'astra_baseline.txt').write_text(txt+'\n')
    (a.out/'astra_baseline.json').write_text(json.dumps(out, indent=1)+'\n')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'soft-batch':
        return cmd_soft_batch(*sys.argv[2:5])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('grasp-render', 'grasp-ask', 'soft-labels', 'snap', 'table'):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, required=True)
        s.add_argument('--backend', default='gpu')
        s.add_argument('--grasps', type=int, default=6)
        s.add_argument('--objects', nargs='*', default=list(RIGID))
        s.add_argument('--layouts', type=int, default=8)
        s.add_argument('--risk-snapshots', type=Path, default=ROOT/'outputs/risk_mvp/snapshots')
        s.add_argument('--render-only', action='store_true')
    q = sub.add_parser('seq', help='extra arguments go to eval_seq.py')
    q.add_argument('--snapshots', type=Path, required=True)
    q.add_argument('--out', type=Path, required=True)
    q.add_argument('--objects', nargs='*', default=list(RIGID))
    q.add_argument('--instances', type=int, default=8)
    q.add_argument('--grasps', type=int, default=6)
    w = sub.add_parser('soft')
    w.add_argument('--grasp', choices=('posecoder', 'astra'), required=True)
    w.add_argument('--base', type=Path, required=True, help='OUT of soft-labels / grasp-ask')
    w.add_argument('--out', type=Path, required=True)
    w.add_argument('--pastries', nargs='*', default=list(PASTRIES))
    w.add_argument('--instances', type=int, default=4)
    w.add_argument('--grasps', type=int, default=6)
    a, rest = ap.parse_known_args()
    if rest and a.cmd != 'seq':
        ap.error(f'unknown arguments {rest}')
    dict(**{'grasp-render': cmd_grasp_render, 'grasp-ask': cmd_grasp_ask, 'soft-labels': cmd_soft_labels,
            'snap': cmd_snap, 'table': cmd_table, 'soft': cmd_soft})[a.cmd](a) if a.cmd != 'seq' else cmd_seq(a, rest)


if __name__ == '__main__':
    main()
