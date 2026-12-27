"""只检查归档配对、上限和调度；不训练、不启动仿真。"""
import csv
from types import SimpleNamespace

import pytest

from risk_mvp.frontend import censor_t as T, censor_k as K, censor_q as Q, censor_r as R, censor_l as L


def test_5090_only(monkeypatch, tmp_path):
    monkeypatch.setattr(Q.P.torch.cuda, 'is_available', lambda: False)
    prior = Q.PRIOR
    with pytest.raises(SystemExit, match='5090'):
        T.run(tmp_path)
    with pytest.raises(SystemExit, match='5090'):
        T.worker(tmp_path, 'd52_test')
    assert Q.PRIOR == prior and R.S.belief_quantile is R.quantile
    assert not list(tmp_path.iterdir())


def test_frozen_inputs_and_resume(monkeypatch, tmp_path):
    monkeypatch.setattr(Q.P, 'require_5090', lambda: 'RTX 5090')
    monkeypatch.setattr(L, 'prepare', lambda root: None)
    monkeypatch.setattr(T, 'report', lambda root: None)
    calls = []

    def submit(cmd, env, **kw):
        assert cmd[cmd.index('-m')+1] == 'risk_mvp.frontend.censor_t'
        split = cmd[cmd.index('worker')+1]
        assert ('FRONTEND_HOLDOUT' in env) == (split == 'd52_test')
        calls.append(split)
        (tmp_path/'eval'/f'{L.BASE}_{split}'/'results.json').write_text('{}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(L.subprocess, 'run', submit)
    T.run(tmp_path)
    T.run(tmp_path)
    assert calls == ['d52_test', 'd52_train']
    assert K.digest(tmp_path/'props/translator.json') == K.digest(T.PRIOR)
    assert K.digest(tmp_path/'need.json') == K.digest(L.SOURCE/'need.json')


def test_report_and_wrong_prior(tmp_path):
    # 只在临时目录内构造配对测试数据。
    props = K.read(T.PRIOR)
    with pytest.raises(ValueError, match='预测'):
        T.paired(T.SOURCE, 'd52_test')
    for split in L.JOBS:
        src = T.SOURCE/'eval'/f'{L.BASE}_{split}'
        out = tmp_path/'eval'/src.name
        out.mkdir(parents=True)
        data = K.read(src/'results.json')
        data['astra_props'] = {o: props[o] for o in T.D.split()[split]}
        for row in data['records']:
            p = props[row['object']]
            f = row['attempts'][0]['force_module']
            cap = min(25., .9*R.quantile(p['safe_force_N'], p['sigma_log'], .2))
            f.update(q_hi_N=round(cap, 3), q_lo_N=min(f['need_N'], round(cap, 3)),
                     over_cap=f['need_N'] > cap, max_forces={n:min(v,cap) for n,v in f['max_forces'].items()})
        K.save(out/'results.json', data)
        K.save(out/'need_used.json', K.read(src/'need_used.json'))
    T.report(tmp_path)
    with (tmp_path/'R_vs_T.csv').open(encoding='utf-8-sig') as stream:
        rows = {r['group']:r for r in csv.DictReader(stream)}
    assert len(rows) == 56 and rows['all']['n'] == '1248'
    assert rows['d52_test']['R_held'] == '252' and rows['test_other17']['n'] == '408'
    assert all(float(row['held_pp']) == 0 for row in rows.values())
