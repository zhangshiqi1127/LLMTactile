"""Task 2026-12-13-censor-B: CensorBayes on the 48-object dataset, with the 24 new RIGID objects added to the risk
line's data (the 8 new soft objects wait for their FEM parameters: task censor-C). The risk line's code is used as it
is (collect.py, collect_data.py, multi_data.py, train_risk.py); this script only adds the new objects in this process:

  objects     x5.install: the 32 new objects in objects.CATALOG (mass mass_g.value of the parameter review, plain
              instances only, catalogue mass), the 48-object split.
  thresholds  each new rigid object gets its own strength range: damage.scenario_force_N of the parameter review
              (docs/dataset_48_nominal_parameter_review_v8.json, 5090), installed as an objects.CATEGORIES entry
              'review:<id>'. appearance.sample_instance draws an instance's base strength log-uniform in it and the
              regions' coefficients around it, as for every old object (no separate weak region: plain instances).
  regions     the partition Astra saw in task censor-A1 (5 regions, default partition; the region numbers on its
              sheets): read from the A1 sheets' summary.json, so Astra's region labels and the episode's regions
              are the same patches. appearance.canonical_partition is wrapped to return it for the new objects.
  labels      Astra's labels: the old objects' outputs/risk_mvp/vlm_cues/labels.json plus A1's labels.json.
  snapshots   the "already touching" start state the risk line's episodes need, from the grasp program
              (policies/agent_Z.py, task Z) as e2e.py snap does: the first of --layouts layouts whose thumb, index and
              middle all touch at the end of the close. An object without one is left out (reported).
  collect     collect.py on the new rigid objects (instances x grasps, data policies equal / tactile / vlm / oracle,
              force scales), into a new directory; the old objects keep their collected data.
  train       train_risk.py --data multi --model censorbayes (as task Q), with multi_data's groups taken from the
              48-object split: per group the old objects from their collect directories and the new rigid ones
              from this task's, the split's test objects held out. Reports the trained model against the
              handwritten prior (Astra's labels) and the Bayes baselines on the held-out objects, per group.

  python risk_mvp/frontend/censor_b.py prepare --out $B
  python risk_mvp/frontend/censor_b.py snap --out $B
  python risk_mvp/frontend/censor_b.py collect --out $B [-- extra collect.py arguments]
  python risk_mvp/frontend/censor_b.py train --out $B [-- extra train_risk.py arguments]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.frontend import x5  # noqa: E402

A1_SUMMARY = ROOT/'tmp-censor-results/sheets/summary.json'
A1_LABELS = ROOT/'tmp-censor-results/vlm/labels.json'
OLD_LABELS = ROOT/'outputs/risk_mvp/vlm_cues/labels.json'
OLD_APPEARANCE = ROOT/'outputs/risk_mvp/appearance'
OLD_DIRS = dict(collect=ROOT/'outputs/risk_mvp/collect', collect2=ROOT/'outputs/risk_mvp/collect_v2',
                soft=ROOT/'outputs/risk_mvp/soft_collect_b1')
SOFT_GROUP = '柔软可压缩'
GROUP_OF = dict(local_damage='local', fragile='fragile', hard='hard', deformable='deformable')   # split -> multi_data
POLICY = ROOT/'risk_mvp/frontend/policies/agent_Z.py'
FINGERS = ('thumb', 'index', 'middle')
SURFACE_TOL_MM = 3.


# ---------------------------------------------------------------- inputs
def scenario_range(entry) -> tuple:
    """(lo, hi) N from damage.scenario_force_N: [lo, hi], {'min'/'low'/'lo': .., 'max'/'high'/'hi': ..},
    {'value': [lo, hi]} / {'range': ..}, or a string like '5-20' / '5–20 N'."""
    v = entry
    if isinstance(v, dict):
        for a, b in (('min', 'max'), ('low', 'high'), ('lo', 'hi'), ('lower', 'upper'), ('min_N', 'max_N')):
            if a in v and b in v:
                return _check(float(v[a]), float(v[b]))
        for k in ('value', 'range', 'range_N', 'candidate', 'candidate_N', 'values'):
            if k in v:
                return scenario_range(v[k])
        for x in v.values():                          # any other layout: the first value that is a range
            try:
                return scenario_range(x)
            except (ValueError, TypeError):
                pass
        raise ValueError(f'no range in {v!r}')
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return _check(float(v[0]), float(v[1]))
    if isinstance(v, str):
        nums = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', v)]
        if len(nums) == 2:
            return _check(*nums)
    raise ValueError(f'no range in {v!r}')


def _check(lo, hi):
    if not (0 < lo <= hi):
        raise ValueError(f'bad range {lo}..{hi}')
    return lo, hi


def review_ranges(path: Path = x5.REVIEW) -> dict:
    """{id: (lo, hi) N} of damage.scenario_force_N for every object of the review that has it."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and 'objects' in d:
        d = d['objects']
    items = d.items() if isinstance(d, dict) else ((e.get('id'), e) for e in d)
    out = {}
    for oid, e in items:
        if isinstance(e, dict) and oid is not None and isinstance(e.get('damage'), dict) \
                and e['damage'].get('scenario_force_N') is not None:
            out[oid] = scenario_range(e['damage']['scenario_force_N'])
    return out


def new_rigid(ready: dict = None) -> list:
    ready = ready or x5.readiness()
    return [o for o in x5.new_ids(ready) if ready[o]['group'] != SOFT_GROUP]


def a1_partitions(path: Path = A1_SUMMARY) -> dict:
    """{id: (Partition, info)} of the new rigid objects, as Astra saw them in task censor-A1."""
    from risk_mvp.appearance import fingerprint
    from risk_mvp.regions import Partition
    out = {}
    for oid, e in json.loads(Path(path).read_text()).items():
        r = e.get('regions')
        if not r or 'centers' not in r:               # soft objects: one region, not partitioned
            continue
        part = Partition(np.asarray(r['centers'], float), np.zeros(0, int), np.asarray(r['area'], float),
                         np.asarray(r['centroid'], float), np.asarray(r['normal'], float),
                         np.asarray(r['flatness'], float), seed=int(r.get('seed', 0)), meta=r.get('meta') or {})
        info = dict(e.get('partition') or {})
        fp = fingerprint(part)
        if info.get('fingerprint') and info['fingerprint'] != fp:
            raise ValueError(f'{oid}: A1 partition fingerprint {info["fingerprint"]} != rebuilt {fp}')
        info.update(source='task censor-A1 sheets (default partition)', k=part.k, seed=part.seed, separate=None,
                    contacts=None, fingerprint=fp)
        out[oid] = (part, info)
    return out


def install(review: Path = x5.REVIEW, a1_summary: Path = A1_SUMMARY) -> dict:
    """The new objects, their strength ranges and the A1 partitions, in this process. Returns
    dict(ranges, partitions, rigid)."""
    from risk_mvp import appearance as A, objects as O
    x5.install(review)
    ranges = review_ranges(review)
    rigid = new_rigid()
    missing = [o for o in rigid if o not in ranges]
    if missing:
        raise SystemExit(f'no damage.scenario_force_N in the review for {missing}')
    for oid in rigid:
        cat = f'review:{oid}'
        O.CATEGORIES[cat] = tuple(ranges[oid])
        O.CATALOG[oid]['category'] = cat
    parts = a1_partitions(a1_summary)
    if not getattr(A.canonical_partition, '_censor_b', False):
        orig = A.canonical_partition

        def canonical_partition(oid, snapshots=None):
            if oid in parts:
                return parts[oid]
            return orig(oid, snapshots)
        canonical_partition._censor_b = True
        A.canonical_partition = canonical_partition
    return dict(ranges=ranges, partitions=parts, rigid=rigid)


# ---------------------------------------------------------------- prepare
def cmd_prepare(a):
    """Merged appearance manifest and labels, the strength ranges, and a check that A1's regions sit on the
    simulated object's surface (same object frame)."""
    import trimesh
    from risk_mvp import objects as O
    from risk_mvp.appearance import fingerprint, mark_regions
    from risk_mvp.regions import object_mesh, partition
    import shutil
    out = Path(a.out)
    (out/'a1').mkdir(parents=True, exist_ok=True)       # the A1 inputs, copied: a censor upload replaces tmp-censor-results
    shutil.copy(a.a1_summary, out/'a1/summary.json')
    shutil.copy(a.a1_labels, out/'a1/labels.json')
    a.a1_summary, a.a1_labels = out/'a1/summary.json', out/'a1/labels.json'
    inst = install(a.review, a.a1_summary)
    (out/'appearance').mkdir(parents=True, exist_ok=True)
    manifest = json.loads((a.old_appearance/'manifest.json').read_text())
    labels = json.loads(a.old_labels.read_text())
    a1 = json.loads(a.a1_labels.read_text())
    checks, bad = {}, []
    for oid in inst['rigid']:
        part, info = inst['partitions'].get(oid, (None, None))
        lab = a1.get(f'{oid}/plain')
        c = dict(range_N=list(inst['ranges'][oid]), mass_kg=O.CATALOG[oid]['mass_kg'], labels=bool(lab and lab.get('regions')))
        if part is None:
            c['error'] = 'no A1 partition'
        else:
            hull = object_mesh(O.region_spec(oid))
            _, dist, _ = trimesh.proximity.closest_point(hull, part.centers)
            c['region_centre_off_surface_mm'] = round(float(dist.max()*1000), 2)
            c['same_as_recomputed_partition'] = fingerprint(partition(hull, 5, seed=0)) == info['fingerprint']
            c['contactable_regions'] = mark_regions(part)
            manifest[oid] = dict(category=O.CATALOG[oid]['category'], strength_range_N=list(inst['ranges'][oid]),
                                 partition=info, regions=part.to_json(), mark_regions=mark_regions(part),
                                 variants={'plain': {}})
            if c['region_centre_off_surface_mm'] > SURFACE_TOL_MM:
                c['error'] = 'A1 regions are not on the simulated surface (object frame differs)'
        if not c['labels']:
            c['error'] = c.get('error') or 'no A1 labels'
        if 'error' in c:
            bad.append(oid)
        else:
            labels[f'{oid}/plain'] = lab
        checks[oid] = c
        print(oid, json.dumps(c, ensure_ascii=False), flush=True)
    (out/'appearance/manifest.json').write_text(json.dumps(manifest, indent=1)+'\n')
    (out/'labels.json').write_text(json.dumps(labels, indent=1, ensure_ascii=False)+'\n')
    res = dict(objects=checks, failed=bad, ok=[o for o in inst['rigid'] if o not in bad])
    (out/'prepare.json').write_text(json.dumps(res, indent=1, ensure_ascii=False)+'\n')
    print(f'{len(res["ok"])} of {len(inst["rigid"])} new rigid objects ready; failed: {bad}')


# ---------------------------------------------------------------- snapshots from the grasp program
def cmd_snap(a):
    from risk_mvp.frontend import api, e2e, harness as H
    from risk_mvp.grasp import library as L
    inst = install(a.review, a.a1_summary)
    ok = json.loads((Path(a.out)/'prepare.json').read_text())['ok']
    objects = [o for o in (a.objects or ok) if o in ok]
    policy = H.load_policy(a.policy)
    out = Path(a.out)/'snapshots'
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for oid in objects:
        split = 'train' if oid in H.SPLITS['train'] else 'holdout'
        seed = H.SPLIT_SEED[split]
        part, pinfo = inst['partitions'][oid]
        risk_snap = dict(k_regions=part.k, partition_seed=pinfo['seed'], partition_separate=None)
        lays = H.layouts(oid, a.layouts, seed)
        runner = H.SimRunner(oid, lays, backend=a.backend, hold='plan')
        plans = {}
        for l in lays:
            e = l['layout']
            obs = api.observe(runner.centers[e], L.world_verts(runner.hull, l['yaw_deg']),
                              H.rng_for(seed, oid, e, 'obs', 0), attempt=0)
            p, err = api.validate(policy.plan(obs))
            if p is not None:
                p['center_meas'] = obs['center']
                plans[e] = p
        caps = {}

        def hook(fs, envs, phase):
            if phase == 'close':
                caps.setdefault(fs, []).append((envs, e2e.capture(runner.sc)))
        rows = runner.run(plans, on_phase_end=hook) if plans else {}
        chosen = None
        for e in sorted(plans):
            fs = plans[e]['finger_set']
            cap = next((c for envs, c in caps.get(fs, []) if e in envs), None)
            if cap is None or rows[e].get('pre_touch'):
                continue
            if all(cap['touch'][f][e] for f in FINGERS):
                chosen = e2e.snapshot_from(cap, e, oid, risk_snap, part, fs, e)
                chosen.update(source=f'grasp program {Path(a.policy).name}', partition_fingerprint=pinfo['fingerprint'],
                              module_a_outcome_at_plan_force=H.outcome_of(rows[e]))
                break
        if chosen is None:
            summary[oid] = dict(error=f'no layout of {a.layouts} ended the close with thumb, index and middle touching',
                                outcomes=sorted({H.outcome_of(r) for r in rows.values()}))
        else:
            (out/f'{oid}.json').write_text(json.dumps(chosen, indent=1)+'\n')
            regs = {f: chosen['contacts'][f]['region'] for f in FINGERS}
            summary[oid] = dict(layout=chosen['layout'], finger_set=chosen['finger_set'], regions=regs,
                                distinct_regions=len(set(regs.values())),
                                touch_N={f: round(chosen['contacts'][f]['fn'], 3) for f in FINGERS},
                                outcome_at_plan_force=chosen['module_a_outcome_at_plan_force'])
        print(oid, json.dumps(summary[oid]), flush=True)
        (out/'summary.json').write_text(json.dumps(summary, indent=1)+'\n')
        del runner
    n = sum('error' not in v for v in summary.values())
    print(f'snapshots for {n} of {len(objects)} objects; WROTE {out}')


# ---------------------------------------------------------------- collect / train with the risk line's code
def cmd_collect(a):
    install(a.review, a.a1_summary)
    out = Path(a.out)
    objects = sorted(p.stem for p in (out/'snapshots').glob('new_*.json'))
    if not objects:
        raise SystemExit('no snapshots: run snap first')
    from risk_mvp import collect
    sys.argv = ['collect.py', '--snapshots', str(out/'snapshots'), '--appearance', str(out/'appearance'),
                '--vlm-labels', str(out/'labels.json'), '--out', str(out/'collect'), '--objects', *objects,
                '--backend', a.backend, *a.rest]
    print(' '.join(sys.argv), flush=True)
    collect.main()


def groups48(split: Path = x5.SPLIT48, new_dir_objects=None) -> dict:
    """multi_data group -> {source: (train objects, held-out objects)}: old objects from their risk-line collect
    directory (multi_data.SPLIT's source of the group), new rigid objects from 'new' (this task's collect), new soft
    objects left out. new_dir_objects: the new objects that have data (others are dropped)."""
    from risk_mvp import multi_data as MD
    ready = x5.readiness()
    out = {}
    for key, g in json.loads(Path(split).read_text())['groups'].items():
        grp = GROUP_OF[key]
        src_old = MD.SPLIT[grp]['source']
        d = {}
        for part, idx in (('train', 0), ('test', 1)):
            for e in g[part]:
                oid = e['id']
                if oid in ready and ready[oid]['kind'] == 'new':
                    if ready[oid]['group'] == SOFT_GROUP or (new_dir_objects is not None and oid not in new_dir_objects):
                        continue
                    src = 'new'
                else:
                    src = src_old
                d.setdefault(src, ([], []))[idx].append(oid)
        out[grp] = d
    return out


def make_build(groups: dict, dirs: dict):
    """A multi_data._build over groups48 (several collect directories per group)."""
    from risk_mvp import collect_data as CD, multi_data as MD, soft_data as SD

    def _build(sequential, appearance, cfg, dirs_=None, seed=0, no_group=False, probe_rho=None, **kw):
        train, val, info = [], [], {}
        for gi, g in enumerate(MD.GROUPS):
            onehot = np.zeros(len(MD.GROUPS)) if no_group else np.eye(len(MD.GROUPS))[gi]
            info[g] = {}
            for src, (tr_o, va_o) in groups.get(g, {}).items():
                d = Path(dirs[src])
                if not d.exists():
                    info[g][src] = f'missing {d}'
                    continue
                if src == 'soft':
                    fn = SD.build_sequential if sequential else SD.build
                    tr, va, _ = fn(d, None, cfg, seed=seed, val_objects=va_o, objects=tr_o+va_o, group_prefix=onehot,
                                   **kw)
                else:
                    fn = CD.build_sequential if sequential else CD.build
                    tr, va, _ = fn(d, appearance, cfg, seed=seed, val_objects=va_o, objects=tr_o+va_o,
                                   group_prefix=onehot, probe_rho=probe_rho, **kw)
                for s in tr+va:
                    s['obj']['group'] = g
                train += tr
                val += va
                info[g][src] = dict(train_objects=tr_o, heldout=va_o, train_samples=len(tr), val_samples=len(va))
        return train, val, info
    return _build


def cmd_train(a):
    install(a.review, a.a1_summary)
    from risk_mvp import multi_data as MD, train_risk
    out = Path(a.out)
    have = {p.stem for p in (out/'collect').glob('new_*.jsonl')}
    groups = groups48(new_dir_objects=have)
    (out/'groups48.json').write_text(json.dumps(groups, indent=1)+'\n')
    print('groups:', json.dumps(groups), flush=True)
    MD._build = make_build(groups, dict(OLD_DIRS, new=out/'collect'))
    sys.argv = ['train_risk.py', '--data', 'multi', '--no-geometry', '--model', 'censorbayes',
                '--appearance', str(out/'appearance'), '--out', str(out/'train'), *a.rest]
    print(' '.join(sys.argv), flush=True)
    train_risk.main()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--review', type=Path, default=x5.REVIEW)
    ap.add_argument('--a1-summary', type=Path, default=A1_SUMMARY)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--a1-labels', type=Path, default=A1_LABELS)
    p.add_argument('--old-labels', type=Path, default=OLD_LABELS)
    p.add_argument('--old-appearance', type=Path, default=OLD_APPEARANCE)
    s = sub.add_parser('snap')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--policy', type=Path, default=POLICY)
    s.add_argument('--layouts', type=int, default=12)
    s.add_argument('--objects', nargs='*')
    s.add_argument('--backend', default='gpu')
    c = sub.add_parser('collect')
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--backend', default='gpu')
    c.add_argument('rest', nargs=argparse.REMAINDER)
    t = sub.add_parser('train')
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('rest', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd != 'prepare' and a.a1_summary == A1_SUMMARY and (Path(a.out)/'a1/summary.json').exists():
        a.a1_summary = Path(a.out)/'a1/summary.json'      # the copy prepare made
    if getattr(a, 'rest', None) and a.rest[0] == '--':
        a.rest = a.rest[1:]
    dict(prepare=cmd_prepare, snap=cmd_snap, collect=cmd_collect, train=cmd_train)[a.cmd](a)


if __name__ == '__main__':
    main()
