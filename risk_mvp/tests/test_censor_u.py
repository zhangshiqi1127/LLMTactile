"""离线检查。只用构造的分歧值和归档记录，不训练、不启动仿真。"""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from risk_mvp.frontend import censor_u as U


def test_rank_uses_only_training_objects():
    values = {'a':1., 'b':2., 'c':3., 'other':10., 'low':.01}
    assert U.schedule(values, ['a','b','c']) == {
        'a':.26666667, 'b':.2, 'c':.13333333, 'other':.1, 'low':.3}
    assert U.schedule({'a':1., 'b':1.}, ['a']) == {'a':.2, 'b':.2}


def test_device_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(U.P.torch.cuda, 'is_available', lambda: False)
    for fn in (lambda: U.run(tmp_path), lambda: U.worker(tmp_path, 'd52_test')):
        with pytest.raises(SystemExit, match='5090'):
            fn()
    assert not list(tmp_path.iterdir())


def test_bounds_and_floor():
    props = U.K.read(U.T.PRIOR)
    for p in props.values():
        lo, mid, hi = [U.cap(dict(p,cap_quantile=q)) for q in (.1,.2,.3)]
        assert 0 < lo <= mid <= hi <= 25
        assert mid == pytest.approx(min(25., U.R.with_margin(p['safe_force_N'], p['sigma_log'], .2)))
    fingers = ('thumb','index','middle')
    p = dict(props['ph_cupcake'], cap_quantile=.1)
    targets = {f: np.full(1, 2. if f=='thumb' else 1.) for f in fingers}
    with patch.object(U.FB, 'FBLoop', U.Adaptive):
        cls = U.Q.need_force.need_loop(U.K.read(U.L.SOURCE/'need.json'))
        lp = cls(SimpleNamespace(E=1), fingers, targets, p['mass_kg'],
                 U.FB.object_hazard(p['safe_force_N'],sigma=p['sigma_log']),
                 slip=False, q='moduleB_fb_q', props=p)
    assert lp.q_hi == U.cap(p) and lp.q_lo == min(lp.need,lp.q_hi)
    assert targets['index'][0] == pytest.approx(lp.q_lo/2)
    assert lp.summary(0)['cap_quantile'] == .1


def test_only_two_batches(monkeypatch, tmp_path):
    monkeypatch.setattr(U.P,'require_5090',lambda: 'RTX 5090')
    monkeypatch.setattr(U.L,'prepare',lambda p: None)
    monkeypatch.setattr(U.S,'OUT',tmp_path)
    (tmp_path/'translator.pt').touch()
    monkeypatch.setattr(U,'members',lambda: {o:np.arange(5)*i/100 for i,o in enumerate(U.K.read(U.T.PRIOR))})
    monkeypatch.setattr(U,'report',lambda p: None)
    calls = []
    def submit(cmd,env,**kw):
        split = cmd[cmd.index('worker')+1]
        assert cmd[cmd.index('-m')+1] == 'risk_mvp.frontend.censor_u'
        assert ('FRONTEND_HOLDOUT' in env) == (split == 'd52_test')
        calls.append(split)
        (tmp_path/'eval'/f'{U.L.BASE}_{split}'/'results.json').write_text('{}')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(U.L.subprocess, 'run', submit)
    U.run(tmp_path)
    U.run(tmp_path)
    assert calls == ['d52_test','d52_train']
    adaptive = U.K.read(tmp_path/'adaptive.json')
    for o, p in U.K.read(U.T.PRIOR).items():
        assert .1 <= adaptive[o].pop('cap_quantile') <= .3
        assert p == adaptive[o]
