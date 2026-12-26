"""censor-K 的策略、采集和配对检查。使用合成回合，不调用大模型或仿真器。"""
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from risk_mvp.frontend import censor_k as K


def make_run(out, method, split):
    out.mkdir(parents=True, exist_ok=True)
    collecting = method in K.LEVELS
    fixed = collecting or method == 'O02_fixed2'
    rows = []
    for oid in K.dataset52.split()[split]:
        for i in range(K.LAYOUTS):
            outcome = ('held', 'broke', 'lost_lift', 'table')[i % 4]
            a = dict(outcome=outcome, threshold_N=3., broke=outcome == 'broke', max_finger_N={'thumb': 1.})
            if not fixed:
                a['force_module'] = dict(mode='moduleB_fb_q')
                if method.endswith('need_alloc'):
                    a['force_module']['over_cap'] = i == 0
            rows.append(dict(object=oid, layout=i, yaw_deg=i, mu=.7, mass_factor=1., first=outcome,
                             final=outcome, attempts=[a], n_attempts=1))
    result = dict(split=split, seed=K.COLLECT_SEED if collecting else K.SEEDS[split],
                  policy_md5=K.D20_MD5 if method == 'D20_need_alloc' else K.O02_MD5,
                  hold='sufficient' if fixed else 'moduleB_fb_q', damage=True, records=rows)
    K.save(out/'results.json', result)
    if fixed:
        K.save(out/'level.json', dict(level=K.LEVELS.get(method, 2)))
    return result


def test_grade_replacement(tmp_path):
    assert K.harness.file_md5(K.agent_O02.__file__) == K.O02_MD5
    assert K.harness.file_md5(K.D20) == K.D20_MD5
    (tmp_path/'astra').mkdir()
    K.save(tmp_path/'astra/grades.json', {K.BERRY: {'grade': 'fragile'}})
    K.grades(tmp_path)
    old = K.read(K.J_GRADES)
    new = K.read(tmp_path/'grades.json')
    assert new.pop(K.BERRY)['grade'] == 'fragile'
    old.pop(K.BERRY)
    assert len(new) == 51 and new == old


@pytest.mark.parametrize('method', ['L0.25', *K.METHODS])
def test_routes(monkeypatch, tmp_path, method):
    from risk_mvp.frontend import eval_stages, slip_reflex
    monkeypatch.setattr(sys, 'argv', sys.argv.copy())
    monkeypatch.setattr(K.dataset52, 'install', lambda **kw: None)
    monkeypatch.setattr(K.censor_c, 'install_sustained', lambda: None)
    monkeypatch.setattr(K.censor_c, 'install_fixed', lambda level: None)
    monkeypatch.setattr(slip_reflex, 'FBLoop', slip_reflex.FBLoop)
    monkeypatch.setattr(K.harness, 'HOLD_MODES', (*K.harness.HOLD_MODES, 'moduleB_fb_q'))
    monkeypatch.setitem(K.harness.SPLITS, 'd52_train', ('toy',))
    (tmp_path/'D20.py').write_bytes(K.D20.read_bytes())
    K.save(tmp_path/'need.json', dict(k={'2': 1., '3': 1.}, quantile=.7))
    calls = []

    def fake_run(a):
        calls.append(a)
        assert K.harness.MAX_ATTEMPTS == 1 and a.damage and a.layouts == 24
        assert a.split == 'd52_train'
        assert a.seed == (2 if method in K.LEVELS else 5300)
        assert K.harness.file_md5(a.policy) == (K.D20_MD5 if method == 'D20_need_alloc' else K.O02_MD5)
        assert K.objects.mesh_path('ph_strawberry').is_relative_to(tmp_path/'assets')
        if method.endswith('alloc') or method.endswith('q10'):
            assert a.astra == str(tmp_path/'props/translator.json')
            assert a.hold == 'moduleB_fb_q'
        make_run(Path(a.out), method, a.split)
    monkeypatch.setattr(eval_stages, 'cmd_run', fake_run)
    K.worker(tmp_path, method if method in K.LEVELS else method+':d52_train')
    assert len(calls) == 1


def test_train_guard(tmp_path):
    with pytest.raises(ValueError, match='只能'):
        K.grasp(tmp_path, 'L1', 'd52_test')
    with pytest.raises(ValueError, match='八档'):
        K.fit(tmp_path)
    for method in K.LEVELS:
        out = tmp_path/'data'/method
        result = make_run(out, method, 'd52_train')
    result['records'][0]['attempts'][0]['threshold_N'] += .5
    K.save(out/'results.json', result)
    with pytest.raises(ValueError, match='阈值'):
        K.fit(tmp_path)
    result['records'][0]['n_attempts'] = 2
    K.save(out/'results.json', result)
    with pytest.raises(ValueError, match='重试'):
        K.fit(tmp_path)


def test_report(tmp_path):
    for split in K.SEEDS:
        for method in K.METHODS:
            out = tmp_path/'eval'/f'{method}_{split}'
            result = make_run(out, method, split)
    K.report(tmp_path)
    with (tmp_path/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 55*4
    s = next(r for r in rows if r['group'] == 'all' and r['method'] == 'O02_need_alloc')
    assert int(s['n']) == 1248 and int(s['over_cap']) == 52
    assert [int(s[k]) for k in ('held', 'broke', 'dropped', 'missed')] == [312]*4
    result['records'][0]['yaw_deg'] += 1
    K.save(out/'results.json', result)
    with pytest.raises(ValueError, match='摆放'):
        K.report(tmp_path)


def test_schedule(monkeypatch, tmp_path):
    monkeypatch.setenv('FRONTEND_HOLDOUT', '1')
    monkeypatch.setattr(K, 'prepare', lambda root: None)
    monkeypatch.setattr(K, 'report', lambda root: None)
    jobs = []

    def submit(cmd, env, **kwargs):
        job = cmd[cmd.index('worker')+1]
        assert ('FRONTEND_HOLDOUT' in env) == job.endswith(':d52_test')
        jobs.append(job)
        if job == 'fit':
            for name in ['grades.json', 'translator/translator.pt', 'translator/belief.json',
                         'props/translator.json', 'need.json']:
                p = tmp_path/name
                p.parent.mkdir(exist_ok=True)
                p.touch()
        return SimpleNamespace(returncode=int(job == 'L4' and jobs.count(job) == 1))
    monkeypatch.setattr(K.subprocess, 'run', submit)
    with pytest.raises(SystemExit, match='训练数据不全'):
        K.run(tmp_path)
    assert jobs == ['grades', *K.LEVELS]
    K.run(tmp_path)
    assert jobs[9:] == ['L4', 'fit', *K.EVAL]
    (tmp_path/'need.json').write_text('changed')
    with pytest.raises(ValueError, match='混用'):
        K.run(tmp_path)


def test_fit_only_uses_training_objects(tmp_path, monkeypatch):
    from risk_mvp import censor_bayes
    monkeypatch.setattr(K, 'LAYOUTS', 2)
    train = set(K.dataset52.split()['d52_train'])
    catalog = K.dataset52.all_objects()
    K.save(tmp_path/'grades.json', K.read(K.J_GRADES))
    for label, level in K.LEVELS.items():
        out = tmp_path/'data'/label
        data = make_run(out, label, 'd52_train')
        for r in data['records']:
            a = r['attempts'][0]
            a['plan'] = {'press': ['thumb', 'index']}
            a['max_finger_N'] = {'thumb': level}
            a['broke'] = level >= 4
            outcome = 'lost_lift' if level < 1 else 'broke' if a['broke'] else 'held'
            a['outcome'] = r['first'] = r['final'] = outcome
            if a['broke']:
                a['damage_event'] = dict(region=0, lower_N=2., sustained_N=4.)
        K.save(out/'results.json', data)

    def train_stub(samples, gp, **kwargs):
        assert gp['all']['source'] == 'outcomes'
        assert {s['obj']['oid'] for s in samples} == train
        assert len(samples) == 33*2*8
        return SimpleNamespace(nets=[])

    monkeypatch.setattr(K.dataset52, 'install', lambda **kw: None)
    monkeypatch.setattr(K.censor_c, 'object_info', lambda ids: {
        oid: dict(mass_kg=catalog[oid]['mass_g']/1000, extent_m=[.02, .04, .03]) for oid in ids})
    monkeypatch.setattr(K.censor_c, 'phone15_ranges', lambda: {o: [1., 5.] for o in catalog})
    monkeypatch.setattr(censor_bayes, 'train', train_stub)
    monkeypatch.setattr(K.censor_c, 'belief', lambda ens, grades, info: {
        o: dict(median_N=3., sigma_log=.2, trust=.9) for o in grades})
    K.fit(tmp_path)
    assert set(K.read(tmp_path/'need.json')['objects']) == train
    assert len(K.read(tmp_path/'props/translator.json')) == 52
