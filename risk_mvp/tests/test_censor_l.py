"""censor-L 的力控和配对检查。使用合成接触和已归档的 K 记录，不启动 Genesis。"""
import csv
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from risk_mvp.frontend import censor_l as L, censor_k as K, slip_reflex as S


def loop(thresholds, fraction=1.):
    sc = SimpleNamespace(E=3, object_pose=lambda: (np.zeros((3, 3)), np.tile(np.eye(3), (3, 1, 1))))
    fingers = ('thumb', 'index', 'middle')
    targets = {f: np.full(3, 2. if f == 'thumb' else 1.) for f in fingers}
    props = dict(safe_force_N=[2., 2.], sigma_log=.5)
    return L.cap_loop(K.read(L.SOURCE/'need.json'), fraction)(
        sc, fingers, targets, .1, S.object_hazard([2., 2.], sigma=.5), slip=False,
        q='moduleB_fb_q', props=props, thresholds=thresholds)


@pytest.mark.parametrize('fraction, caps', [(1., [.8, 6., 25.]), (.9, [.72, 5.4, 25.])])
def test_cap_from_closing_through_allocation(fraction, caps):
    lp = loop([.8, 6., 40.], fraction)
    floors = np.minimum(lp.need, caps)
    assert np.allclose(lp.targets['thumb'], floors)
    assert np.allclose(lp.targets['index'], floors/2)
    assert np.allclose(lp.start, floors[:, None]*[1., .5, .5])
    # 走真实 SOCP。三个环境在同一批次内有不同的判损阈值。
    points = [(.03, 0., 0.), (-.03, .01, 0.), (-.03, -.01, 0.)]
    c = {f: dict(point=np.tile(p, (3, 1)), normal=np.tile([-np.sign(p[0]), 0., 0.], (3, 1)),
                 has=np.ones(3, bool), fn=np.ones(3), tangential=np.zeros(3))
         for f, p in zip(lp.fingers, points)}
    lp.tick = lp.ramp_ticks
    lp.update(c, 'close', np.zeros(3, int))
    for i, cap in enumerate(caps):
        assert lp.alloc[i].mode == 'risk_penalty'
        assert np.allclose(lp.alloc[i].fmax.value, cap)
        assert lp.solves[i] == 1 and lp.solve_fail[i] == 0
        assert np.all(lp.fn[i] <= cap+.001)
        info = lp.summary(i)
        assert info['q_hi_N'] == cap and info['cap_mode'] == 'oracle'
        assert info['over_cap'] == (lp.need > cap)
        assert info['slip_tightens'] == 0 and info['predicted_cap_N'] < 2


def test_oracle_needs_a_threshold_per_layout():
    with pytest.raises(ValueError, match='摆放'):
        loop([1.])


def test_frozen_k_and_report(tmp_path):
    # 用原数据构造测试夹具，仅检查验收和汇总逻辑。
    for split in K.SEEDS:
        original = L.SOURCE/'eval'/f'{L.BASE}_{split}'/'results.json'
        out = tmp_path/'eval'/f'oracle_{split}'
        out.mkdir(parents=True)
        data = K.read(original)
        for row in data['records']:
            a = row['attempts'][0]
            fm = a['force_module']
            cap = min(S.FMAX_N, a['threshold_N'])
            fm['max_forces'] = {f: min(v, cap) for f, v in fm['max_forces'].items()}
            fm.update(predicted_cap_N=fm['q_hi_N'], q_hi_N=round(cap, 3), cap_mode='oracle',
                      q_lo_N=round(min(fm['need_N'], cap), 3), over_cap=fm['need_N'] > cap)
        K.save(out/'results.json', data)
    L.report(tmp_path)
    with (tmp_path/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['method'] == 'K' and r['group'] == 'd52_test']
    assert {r['subset']: int(r['n']) for r in rows} == {'all': 456, 'late_over_cap': 90, 'late_with_room': 28}
    assert int(rows[0]['held']) == 238
    assert len((tmp_path/'pairs.csv').read_text().splitlines()) == 1249
    data['records'][0]['attempts'][0]['plan']['offset'][0] += .006
    K.save(out/'results.json', data)
    with pytest.raises(ValueError, match='不配对'):
        L.paired(tmp_path, split)


def test_transitions():
    old = [dict(first=o) for o in ('held', 'lost_hold', 'broke', 'lost_lift')]
    new = [dict(first=o) for o in ('broke', 'held', 'held', 'lost_lift')]
    assert L.transitions(old, new) == dict(held_gained=2, held_lost=1, broke_gained=1, broke_lost=1)


def test_runs_only_missing_pairs(monkeypatch, tmp_path):
    monkeypatch.setattr(L, 'prepare', lambda root: None)
    monkeypatch.setattr(L, 'report', lambda root: None)
    calls = []

    def submit(cmd, env, **kw):
        job = cmd[cmd.index('worker')+1]
        assert ('FRONTEND_HOLDOUT' in env) == (job == 'd52_test')
        calls.append(job)
        split = job
        (tmp_path/'eval'/f'oracle_{split}'/'results.json').write_text('{}')
        return SimpleNamespace(returncode=int(len(calls) == 1))

    monkeypatch.setattr(L.subprocess, 'run', submit)
    with pytest.raises(SystemExit, match='未跑齐'):
        L.run(tmp_path)
    L.run(tmp_path)
    assert calls == ['d52_test', 'd52_train', 'd52_test']


def test_original_manifest_and_layouts(tmp_path, monkeypatch):
    manifest = tmp_path/'manifest.json'
    rev = (L.SOURCE/'revision.txt').read_text().splitlines()[0]
    manifest.write_bytes(subprocess.check_output(['git', 'show', f'{rev}:dataset_release/52/manifest.json']))
    assert K.digest(manifest) == K.read(L.SOURCE/'inputs.json')['manifest.json']
    assets = L.dataset52.all_objects(manifest)
    monkeypatch.setattr(L.H, 'threshold_range', lambda o: tuple(sorted(assets[o]['damage_N'])))
    for split in K.SEEDS:
        L.verify_layouts(split)
