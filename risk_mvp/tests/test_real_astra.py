import json
import sys

import numpy as np
import pytest

from risk_mvp.frontend import real_ac, real_astra, real_risk


def estimates():
    return dict(object=dict(strength='normal', safe_force_N=[3, 10], confidence=.35),
                regions=[dict(id=i, label='strong', safe_force_N=pair, confidence=.4)
                         for i, pair in enumerate([[4,12], [3,9], [2.5,8]])])


@pytest.mark.parametrize('value', [None, [], [0,1], [4,2], [3,float('inf')]])
def test_invalid_interval(value):
    data = estimates()
    data['regions'][2]['safe_force_N'] = value
    with pytest.raises(ValueError):
        real_astra.validated(data)


def test_region_medians_do_not_depend_on_labels():
    data = estimates()
    labels = real_astra.validated(data)
    h, info = real_risk.posterior(labels, [], None, None)
    assert info['object_median_N'] == pytest.approx(np.sqrt(30))
    assert np.array(list(info['region_factors'].values()))*np.sqrt(30) == pytest.approx(np.sqrt([48,27,20]))
    for row in data['regions']:
        row['label'] = 'fragile'
    data['object']['strength'] = 'strong'
    np.testing.assert_allclose(h, real_risk.posterior(real_astra.validated(data), [], None, None)[0])


@pytest.mark.parametrize('asset', ['apple', 'Cupcake_Box'])
def test_astra_intervals(monkeypatch, tmp_path, asset):
    path = tmp_path/'estimate.json'
    path.write_text(json.dumps(estimates()))
    (tmp_path/'localization.json').write_text(json.dumps(dict(asset=f'/data/{asset}/{asset}.obj')))
    from risk_mvp.frontend import kin
    from risk_mvp import allocator

    def forbidden(*args, **kwargs):
        pytest.fail('Unexpected worker or cache access')

    monkeypatch.setattr(real_astra, 'query', forbidden)
    monkeypatch.setattr(real_risk, 'ensemble_worker', forbidden)
    touch = {f: dict(point=pt, normal_in=-pt) for f, pt in zip(real_risk.FINGERS, np.eye(3))}
    monkeypatch.setattr(kin, 'check', lambda *_: dict(touch=touch))
    monkeypatch.setattr(allocator.Allocator, 'solve', lambda *_a, **_kw: dict(
        f=[[3, 4, 0], [0, 0, 2], [1, 2, 2]], finger_normal=dict.fromkeys(touch, 1.), damage_prob_bound=.1,
        eq_slack=0., status='optimal', feasible=True))
    monkeypatch.setattr(sys, 'argv', ['real_ac', str(tmp_path/'obs.npz'), '--risk',
                                      '--mass-kg', '0.206', '--astra-json', str(path), '--policy-only'])

    def plan(source, scale, args):
        obs = dict(center=np.zeros(3), points=np.eye(3))
        targets, info = real_risk.allocate(args, obs, dict(forces=dict.fromkeys(touch, 1.)))
        assert info['planned_norm_N'] == dict(thumb=5., index=2., middle=3.)
        expected = dict.fromkeys(touch, .1) if asset == 'Cupcake_Box' else info['planned_norm_N']
        assert targets == info['target_norm_N'] == expected
        real_ac.check_risk_targets(dict(risk=info, forces=targets))
        assert info['independent_stop'] == (asset == 'apple')
        assert info['strength'] == 'normal'
        assert info['regions'] == dict.fromkeys(touch, 'strong')
        assert info['safe_force_N'] == [3, 10] and info['mass_kg'] == .206
        assert info['astra_source'] == 'astra_json'
        return info

    monkeypatch.setattr(real_ac, 'plan', plan)
    real_ac.main()
    record = json.loads(next(tmp_path.glob('risk/*/astra.json')).read_text())
    assert record['regions'] == estimates()['regions']
    assert record['object'] == estimates()['object']


def test_worker_proxy_and_image(monkeypatch, tmp_path):
    from types import SimpleNamespace
    image = tmp_path/'contacts.png'
    image.write_bytes(b'masked views')
    monkeypatch.setenv('ASTRA_PROXY', 'http://127.0.0.1:17891')
    monkeypatch.setenv('https_proxy', 'http://127.0.0.1:7890')
    monkeypatch.setattr(real_astra.os, 'geteuid', lambda: 1000)
    def worker(cmd, **kw):
        assert kw['env']['ASTRA_PROXY'] == 'http://127.0.0.1:17891'
        assert kw['input'] == b'masked views'
        return SimpleNamespace(returncode=0, stdout=json.dumps(estimates()))
    monkeypatch.setattr(real_astra.subprocess, 'run', worker)
    assert real_astra.query(image, 206, [73,77,71]) == estimates()


def test_no_strength_only_fallback():
    raw = estimates()
    raw['regions'].pop()
    with pytest.raises(ValueError):
        real_astra.validated(raw)


def test_sudo_worker_uses_operator(monkeypatch, tmp_path):
    from types import SimpleNamespace
    image = tmp_path/'masked.png'
    image.write_bytes(b'view')
    monkeypatch.setenv('SUDO_UID','1000')
    monkeypatch.setenv('ASTRA_PROXY','http://127.0.0.1:17891')
    monkeypatch.setattr(real_astra.os,'geteuid',lambda: 0)
    monkeypatch.setattr(real_astra.pwd,'getpwuid',lambda uid: SimpleNamespace(
        pw_name='operator',pw_dir='/home/operator',pw_gid=1001))
    monkeypatch.setattr(real_astra.os,'getgrouplist',lambda user,gid: [gid])
    def run(cmd, **kw):
        assert kw['user'] == 1000 and kw['group'] == 1001
        assert kw['env']['HOME'] == '/home/operator'
        assert kw['input'] == b'view'
        return SimpleNamespace(returncode=0, stdout=json.dumps(estimates()))
    monkeypatch.setattr(real_astra.subprocess,'run',run)
    assert real_astra.query(image,206,[73,77,71]) == estimates()
