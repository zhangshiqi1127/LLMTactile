"""仅检查归档数据、配对和调度，不调用训练器、GPU 或 Genesis。"""
import csv
from types import SimpleNamespace

import pytest

from risk_mvp.frontend import censor_q as Q, censor_k as K, censor_l as L


def test_5090_required(monkeypatch, tmp_path):
    monkeypatch.setattr(Q.P.torch.cuda, 'is_available', lambda: False)
    with pytest.raises(SystemExit, match='5090'):
        Q.run(tmp_path)
    with pytest.raises(SystemExit, match='5090'):
        Q.worker(tmp_path, 'd52_test')
    assert not list(tmp_path.iterdir())


def test_schedule_and_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(Q.P, 'require_5090', lambda: 'RTX 5090')
    monkeypatch.setattr(L, 'prepare', lambda root: None)
    monkeypatch.setattr(Q, 'report', lambda root: None)
    calls = []

    def submit(cmd, env, **kwargs):
        assert cmd[cmd.index('-m')+1] == 'risk_mvp.frontend.censor_q'
        split = cmd[cmd.index('worker')+1]
        assert ('FRONTEND_HOLDOUT' in env) == (split == 'd52_test')
        calls.append(split)
        (tmp_path/'eval'/f'{L.BASE}_{split}'/'results.json').write_text('{}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(L.subprocess, 'run', submit)
    Q.run(tmp_path)
    Q.run(tmp_path)
    assert calls == ['d52_test', 'd52_train']
    assert K.digest(tmp_path/'need.json') == K.digest(L.SOURCE/'need.json')
    assert K.digest(tmp_path/'props/translator.json') == K.digest(Q.PRIOR)


def test_paired_report(tmp_path):
    # 在临时目录用 K 记录替换先验字段，检查汇总与拒绝未配对输入。
    props = K.read(Q.PRIOR)
    for split in K.SEEDS:
        source = L.SOURCE/'eval'/f'{L.BASE}_{split}'
        dest = tmp_path/'eval'/source.name
        dest.mkdir(parents=True)
        data = K.read(source/'results.json')
        data['astra_props'] = {o:props[o] for o in Q.D.split()[split]}
        for r in data['records']:
            fm = r['attempts'][0]['force_module']
            cap = Q.need_force.cap_N(props[r['object']])
            fm.update(q_hi_N=round(cap, 3), q_lo_N=min(fm['need_N'], round(cap, 3)),
                      over_cap=fm['need_N'] > cap)
        K.save(dest/'results.json', data)
        K.save(dest/'need_used.json', K.read(source/'need_used.json'))
    Q.report(tmp_path)
    with (tmp_path/'pairs.csv').open(encoding='utf-8-sig') as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 1248
    assert all(x['K_outcome'] == x['Q_outcome'] for x in pairs)
    data['records'][0]['attempts'][0]['threshold_N'] *= .9
    K.save(dest/'results.json', data)
    with pytest.raises(ValueError, match='配对失败'):
        Q.paired(tmp_path, split)
