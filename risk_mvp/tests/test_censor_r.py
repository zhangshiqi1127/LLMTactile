"""只检查公式、设备限制、调度和归档配对。无需启动训练或仿真。"""
import csv
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from risk_mvp.frontend import censor_r as R, censor_q as Q, censor_k as K, censor_l as L


def test_only_prediction_is_scaled():
    props = K.read(Q.PRIOR)
    for p in props.values():
        args = p['safe_force_N'], p['sigma_log']
        lower = R.quantile(*args, .1)
        assert R.with_margin(*args, .1) == lower
        target = min(25., .9 * R.quantile(*args, .2))
        with patch.object(R.S, 'belief_quantile', R.with_margin):
            assert Q.need_force.cap_N(p) == pytest.approx(target)
            assert min(25., lower) <= target
    assert R.S.belief_quantile is R.quantile


def test_gpu_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(Q.P.torch.cuda, 'is_available', lambda: False)
    with pytest.raises(SystemExit, match='5090'):
        R.run(tmp_path)
    with pytest.raises(SystemExit, match='5090'):
        R.worker(tmp_path, 'd52_test')
    assert R.S.belief_quantile is R.quantile


def test_two_batches_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(Q.P, 'require_5090', lambda: 'RTX 5090')
    monkeypatch.setattr(L, 'prepare', lambda root: None)
    monkeypatch.setattr(R, 'report', lambda root: None)
    calls = []

    def submit(cmd, env, **kwargs):
        assert cmd[cmd.index('-m')+1] == 'risk_mvp.frontend.censor_r'
        split = cmd[cmd.index('worker')+1]
        assert ('FRONTEND_HOLDOUT' in env) == (split == 'd52_test')
        calls.append(split)
        (tmp_path/'eval'/f'{L.BASE}_{split}'/'results.json').write_text('{}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(L.subprocess, 'run', submit)
    R.run(tmp_path)
    R.run(tmp_path)
    assert calls == list(L.JOBS)
    assert K.read(tmp_path/'margin.json')['factor'] == .9


def test_paired_checks_and_subsets(tmp_path):
    # 用 Q 的归档生成临时格式样本，不用作实验结果。
    props = K.read(Q.PRIOR)
    for split in L.JOBS:
        src = R.SOURCE/'eval'/f'{L.BASE}_{split}'
        dest = tmp_path/'eval'/src.name
        dest.mkdir(parents=True)
        data = K.read(src/'results.json')
        for row in data['records']:
            p = props[row['object']]
            cap = min(25., .9*R.quantile(p['safe_force_N'], p['sigma_log'], .2))
            fm = row['attempts'][0]['force_module']
            fm.update(q_hi_N=round(cap, 3), q_lo_N=min(fm['need_N'], round(cap, 3)),
                      over_cap=fm['need_N'] > cap,
                      max_forces={k:min(v, cap) for k,v in fm['max_forces'].items()})
        K.save(dest/'results.json', data)
        K.save(dest/'need_used.json', K.read(src/'need_used.json'))
    R.report(tmp_path)
    with (tmp_path/'metrics.csv').open(encoding='utf-8-sig') as stream:
        sizes = {r['subset']:int(r['n']) for r in csv.DictReader(stream)
                 if r['group']=='d52_test' and r['method']=='R'}
    assert sizes['all'] == 456 and sizes['Q_new_breaks'] == 18 and sizes['Q_new_holds'] == 28
    with pytest.raises(ValueError, match='配对失败'):
        R.paired(R.SOURCE, 'd52_test')
