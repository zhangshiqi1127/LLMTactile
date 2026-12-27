"""验证 90% 施力上限不改变仿真判损阈值。只用归档记录和临时测试数据。"""
import csv
from types import SimpleNamespace

import pytest

from risk_mvp.frontend import censor_m as M, censor_l as L, censor_k as K


def test_margin_report_and_pairing(tmp_path):
    # 用 L 的结果模拟 M 文件格式，测试汇总与阈值检查，不作为实验成绩。
    for split in L.JOBS:
        source = M.SOURCE_L/'eval'/f'oracle_{split}'
        data = K.read(source/'results.json')
        with pytest.raises(ValueError, match='不配对'):
            L.paired(M.SOURCE_L, split, M.FRACTION)
        out = tmp_path/'eval'/source.name
        out.mkdir(parents=True)
        for row in data['records']:
            att = row['attempts'][0]
            fm = att['force_module']
            cap = min(.9 * att['threshold_N'], 25.)
            fm.update(cap_fraction=.9, q_hi_N=round(cap, 3), q_lo_N=round(min(fm['need_N'], cap), 3),
                      over_cap=fm['need_N'] > cap)
            fm['max_forces'] = {key: min(v, cap) for key, v in fm['max_forces'].items()}
        K.save(out/'results.json', data)
    M.report(tmp_path)
    with (tmp_path/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert {r['method'] for r in rows} == {'K', 'L', 'M'}
    assert {r['group']: int(r['n']) for r in rows if r['method'] == 'M' and r['subset'] == 'L_new_breaks'} == {
        'all': 77, 'd52_test': 37, 'd52_train': 40}
    with (tmp_path/'pairs.csv').open(encoding='utf-8-sig') as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 1248
    for row in pairs:
        threshold = float(row['threshold_N'])
        assert float(row['M_cap_N']) == pytest.approx(min(.9*threshold, 25.), abs=.00051)
        if row['L_outcome'] == 'broke':
            assert float(row['L_peak_sustained_N']) > threshold
    data['records'][0]['attempts'][0]['threshold_N'] *= .9
    K.save(out/'results.json', data)
    with pytest.raises(ValueError, match='不配对'):
        L.paired(tmp_path, split, M.FRACTION)


def test_schedule_only_margin(monkeypatch, tmp_path):
    monkeypatch.setattr(M, 'prepare', lambda p: None)
    monkeypatch.setattr(M, 'report', lambda p: None)
    calls = []

    def submit(cmd, env, **kwargs):
        assert cmd[cmd.index('-m')+1] == 'risk_mvp.frontend.censor_m'
        job = cmd[cmd.index('worker')+1]
        assert ('FRONTEND_HOLDOUT' in env) == (job == 'd52_test')
        calls.append(job)
        (tmp_path/'eval'/f'oracle_{job}'/'results.json').write_text('{}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(L.subprocess, 'run', submit)
    M.run(tmp_path)
    M.run(tmp_path)
    assert calls == ['d52_test', 'd52_train']
