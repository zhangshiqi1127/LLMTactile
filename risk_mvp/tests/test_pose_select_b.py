"""只检查选姿、评价入口和汇总，不启动物理仿真。"""
import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from risk_mvp.frontend import api, kin, pose_select_b as task
from risk_mvp.frontend.policies import pose_b as B


def contact():
    return dict(predicted='ok', table_while_closing=False, touch={
        'thumb': dict(tick=1, point=[-.02, 0, 0]), 'index': dict(tick=3, point=[.02, 0, 0])})


def test_contact_limits():
    ref = contact()['touch']
    r = contact()
    assert B.contacts_ok(r, ref)
    r['touch']['index']['tick'] = 32
    assert not B.contacts_ok(r, ref)
    r = contact()
    r['touch']['thumb']['point'][0] += .009
    assert not B.contacts_ok(r, ref)
    assert not B.contacts_ok(dict(contact(), table_while_closing=True), ref)
    assert not B.contacts_ok(dict(contact(), predicted='never_touched'), ref)


@pytest.mark.parametrize('hits,chosen,fallback', [(6, 1, False), (5, 1, False), (4, 2, False), (0, 0, True)])
def test_minimum_reliable_force(monkeypatch, hits, chosen, fallback):
    plans = [dict(offset=np.zeros(3), index=i) for i in range(3)]
    monkeypatch.setattr(B, 'pose_options', lambda obs: plans)
    monkeypatch.setattr(B.grasp_need, 'plan_need', lambda obs, p, r: [3., 1., 2.][p['index']])

    def check(obs, p):
        if not p['offset'].any():
            return contact()
        j, = np.flatnonzero(np.all(B.SHIFTS == p['offset'], axis=1))
        if j < (hits if p['index'] == 1 else 6 if hits else 0):
            return contact()
        return dict(contact(), predicted='never_touched')
    monkeypatch.setattr(kin, 'check', check)
    plan, log = B.select({})
    assert plan is plans[chosen] and log['fallback'] == fallback
    assert log['hits'][1] == hits


def test_actual_candidates(monkeypatch):
    points = {link: np.zeros((1, 3)) for link in kin.HandModel().collision}
    hand = kin.HandModel(link_points=points)
    monkeypatch.setattr(kin, 'model', lambda: hand)
    grid = np.stack(np.meshgrid(*[np.linspace(-.03, .03, 5)]*3), -1).reshape(-1, 3)
    obs = dict(center=np.array([0., 0., .03]), points=grid, height=.06, attempt=0)
    plans = B.pose_options(obs)
    assert len(plans) == len(B.NAMES) == 6
    assert all(api.validate(p)[1] is None for p in plans)
    assert np.allclose(plans[4]['offset'] - plans[1]['offset'], [0, 0, .012])
    assert np.any(kin.hand_fields(plans[5])[0] < kin.hand_fields(plans[0])[0])
    assert api.validate(B.plan(obs))[1] is None
    assert task.harness.file_md5(B.previous.__file__) == task.O02_MD5


def test_single_attempt_entry(monkeypatch, tmp_path):
    # 通过实际的命令行参数解析和抓取评价循环，替换场景与机器人。
    H = task.harness
    monkeypatch.setattr(sys, 'argv', sys.argv.copy())
    monkeypatch.setattr(task.dataset52, 'split', lambda: {'d52_train': ('toy',)})
    monkeypatch.setattr(task.dataset52, 'install', lambda *a, **kw: {})
    monkeypatch.setitem(H.SPLITS, 'd52_train', ('toy',))
    monkeypatch.setattr(H, 'layouts', lambda o, n, s: [
        dict(layout=i, yaw_deg=0., mu=.8, mass_factor=1.) for i in range(n)])
    monkeypatch.setattr(H, 'outcome_of', lambda row: 'table')
    monkeypatch.setattr(task.agent_O02, 'baseline_plan', lambda obs: dict(
        finger_set='pinch', offset=np.zeros(3), quat=[1, 0, 0, 0]))

    def simulate(plans):
        assert task.objects.mesh_path(task.BERRY).is_relative_to(tmp_path/'assets')
        assert H.MAX_ATTEMPTS == 1 and H.hold_forces is task.pose_select.tight_forces
        return {i: dict(lift_m=0.) for i in plans}
    monkeypatch.setattr(H, 'SimRunner', lambda *a, **kw: SimpleNamespace(
        centers=np.zeros((24, 3)), hull=np.eye(3), run=simulate))
    task.one(tmp_path, 'D20', 'd52_train', 8)
    rows = json.loads((tmp_path/'d52_train/D20/k8/results.json').read_text())['records']
    assert len(rows) == 24 and all(r['first'] == 'table' and r['n_attempts'] == 1 for r in rows)


def test_paired_report(tmp_path):
    for split, ids in task.dataset52.split().items():
        records = [dict(object=o, layout=i, yaw_deg=0., mu=.8, mass_factor=1., first='held' if i else 'lost_close',
                        final='held' if i else 'lost_close', n_attempts=1, selection=dict(candidate='base'))
                   for o in ids for i in range(24)]
        for method in task.METHODS:
            for k in task.KS:
                out = tmp_path/split/method/f'k{k}'
                out.mkdir(parents=True)
                data = dict(method=method, split=split, seed=task.SEEDS[split], damage=False, hold='sufficient',
                            hold_k=k, force_rule='tight', force_min_n=.25, records=records)
                (out/'results.json').write_text(json.dumps(data))
    task.report(tmp_path)
    with (tmp_path/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 55*4*3
    total = next(r for r in rows if r['group'] == 'all')
    assert int(total['held']) == 52*23 and int(total['dropped']) == 52
    records[0]['n_attempts'] = 2
    with pytest.raises(ValueError):
        task.validate(data, split, k)
    records[0].update(n_attempts=1, yaw_deg=1.)
    (out/'results.json').write_text(json.dumps(data))
    with pytest.raises(ValueError, match='条件不一致'):
        task.report(tmp_path)


def test_new_strawberry(tmp_path):
    import trimesh
    path = task.prepare_berry(tmp_path)
    extent = trimesh.load(path, force='mesh').extents
    assert np.allclose(extent, [.040, .032, .033], atol=.0005)
    assert task.dataset52.all_objects()[task.BERRY]['mass_g'] == 21.75


def test_schedule_and_resume(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv('FRONTEND_HOLDOUT', '1')
    monkeypatch.setattr(kin, 'model', lambda: SimpleNamespace(link_points=lambda: None))
    monkeypatch.setattr(task.dataset52, 'all_objects', lambda: {task.BERRY: {}})
    monkeypatch.setattr(task, 'prepare_berry', lambda root: task.dataset52.SPLIT_FILE)
    monkeypatch.setattr(task, 'report', lambda root: None)

    def submit(cmd, **kwargs):
        method, split, k = cmd[-3:]
        calls.append((method, split, k))
        (tmp_path/split/method/f'k{k}'/'results.json').write_text('{}')
        return SimpleNamespace(returncode=int(len(calls) == 1))

    monkeypatch.setattr(task.subprocess, 'run', submit)
    with pytest.raises(SystemExit, match='未完成'):
        task.run(tmp_path)
    assert len(set(calls)) == 24 and calls[0] == ('D20', 'd52_train', '8')
    task.run(tmp_path)
    assert len(calls) == 25 and calls[-1] == calls[0]
