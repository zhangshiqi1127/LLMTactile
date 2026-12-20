"""Cache tests with no robot, camera, model, or external requests."""
import json

import numpy as np
import pytest

from risk_mvp.frontend.astra_cache import PatchCache


def test_registered_patches(tmp_path):
    mesh = tmp_path/'apple.obj'
    mesh.write_text('mesh v1')
    src = tmp_path/'obs.npz'
    xyz = np.array([[35., 0, 0], [-35., 15., 0], [-35., -15., 0]])
    normals = np.array([[-1., 0, 0], [1., 0, 0], [1., 0, 0]])
    raw = dict(object={'strength': 'normal', 'safe_force_N': [2., 5.]}, mass_g=180,
               regions=[dict(id=i, label=l) for i, l in enumerate(('normal','strong','fragile'))])

    def locate(rot, tr, order):
        fit = dict(method='asset', accepted=True, asset=str(mesh), rotation=rot.tolist(),
                   translation=tr, scale=.001)
        (tmp_path/'localization.json').write_text(json.dumps(fit))
        return PatchCache.for_source(src, xyz[order]@rot.T*.001+tr, normals[order]@rot.T)

    first = locate(np.eye(3), [0,0,0], [0,1,2])
    assert first.lookup() is None
    for fields in ({'safe_force_N': None}, {'safe_force_N': [2., 4.], 'force_prior_source': 'different apple'}):
        first.save(dict(raw, object=fields), tmp_path)
        assert first.lookup() is None
    first.save(raw, tmp_path)
    second = locate(np.array([[0,-1,0],[1,0,0],[0,0,1]]), [.3,.2,.1], [0,2,1])
    answer, matches = second.lookup()
    assert [m['old_id'] for m in matches] == [0,2,1]
    assert answer['regions'][1] == dict(id=1, label='fragile')
    second.normals[1] *= -1
    assert second.lookup() is None
    second.normals[1] *= -1
    second.xyz[0, 2] += 15
    assert second.lookup() is None
    second.save(raw, tmp_path, refresh=True)
    assert len(second.entries) == 1
    mesh.write_text('mesh v2')
    assert locate(np.eye(3), [0,0,0], [0,1,2]).lookup() is None


def test_handprior_without_numeric_bounds(tmp_path):
    from risk_mvp.frontend.real_risk import posterior
    mesh = tmp_path/'fruit.obj'
    mesh.write_text('mesh')
    fit = dict(rotation=np.eye(3), translation=np.zeros(3), scale=1.)
    cache = PatchCache(mesh, fit, np.eye(3), np.eye(3))
    raw = dict(object=dict(strength='normal', confidence=.5, safe_force_N=None), mass_g=206,
               regions=[dict(id=i, label='normal', confidence=.5) for i in range(3)])
    cache.save(raw, tmp_path)
    assert cache.lookup() is None
    answer, _ = cache.lookup(handprior=True)
    labels = dict(object=answer['object'], regions={r['id']: r for r in answer['regions']})
    # Legacy caches remain readable, but are not numerical real-world priors.
    with pytest.raises(ValueError):
        posterior(labels, [], None, None)


def test_risk_penalty_keeps_balance_without_damage_cutoff():
    from risk_mvp.allocator import Allocator, Contacts, GRID_N, gravity_wrench
    contacts = Contacts(np.array([[-.03, 0., 0.], [.03, 0., 0.]]),
                        np.array([[1., 0., 0.], [-1., 0., 0.]]), np.arange(2), ['thumb', 'index'])
    args = dict(w_ext=gravity_wrench(.1, np.eye(3)), mu=.5, fmax=4.,
                hazard=np.stack([GRID_N, GRID_N]))
    capped = Allocator(contacts, 2).solve(**args, eps=.05)
    assert not capped['feasible'] and capped['risk_slack'] > 0
    soft = Allocator(contacts, 2, mode='risk_penalty')
    report = soft.solve(**args)
    assert report['feasible'] and report['damage_prob_bound'] > .05
    assert not soft.solve(**dict(args, fmax=.1))['feasible']


def test_object_only_does_not_relabel_distant_contacts(tmp_path):
    from risk_mvp.frontend.real_risk import posterior
    mesh = tmp_path/'fruit.obj'
    mesh.write_text('mesh')
    fit = dict(rotation=np.eye(3), translation=np.zeros(3), scale=1.)
    cache = PatchCache(mesh, fit, np.eye(3), np.eye(3))
    assert cache.object_prior() is None
    raw = dict(object=dict(strength='normal', confidence=.5, safe_force_N=[2., 4.]), mass_g=206,
               regions=[dict(id=i, label='strong', confidence=.9) for i in range(3)])
    cache.save(raw, tmp_path)
    original = cache.path.read_bytes()
    cache.xyz += .04
    assert cache.lookup(handprior=True) is None
    answer, source = cache.object_prior()
    assert answer['regions'] == [] and answer['object']['safe_force_N'] is None
    assert source == str(tmp_path) and answer['mass_g'] == 206
    with pytest.raises(ValueError):
        posterior(dict(object=answer['object'], regions={}), [], None, None)
    assert cache.path.read_bytes() == original


def test_real_targets_are_not_clipped(tmp_path, monkeypatch):
    from risk_mvp.frontend import api, real_ac
    from risk_mvp.frontend.policies import agent_AC
    plan = dict(finger_set='tripod', offset=[0, .05, .02], quat=[1, 0, 0, 0],
                forces={'thumb': 5., 'index': .05})
    assert api.validate(plan)[0] is None
    monkeypatch.setattr(agent_AC, 'plan', lambda obs: plan)
    path = tmp_path/'obs.npz'
    np.savez(path, center=np.zeros(3), points=np.eye(3), height=.05)
    targets = real_ac.plan(path, force_scale=2.)['forces']
    assert targets['thumb'] == 10. and targets['index'] == .1


def test_optional_allocator_ceiling():
    from risk_mvp.allocator import Allocator, Contacts, gravity_wrench
    contacts = Contacts(np.array([[-.03, 0., 0.], [.03, 0., 0.]]),
                        np.array([[1., 0., 0.], [-1., 0., 0.]]), np.arange(2), ['thumb', 'index'])
    for mass in (.5, .005):
        solver = Allocator(contacts, 2, mode='tactile')
        wrench = gravity_wrench(mass, np.eye(3))
        result = solver.solve(wrench, mu=.5, fmax=None)
        assert result['feasible']
        if mass == .5:
            assert min(result['fn']) > 4.
            assert not solver.solve(wrench, mu=.5, fmax=4.)['feasible']
            assert solver.solve(wrench, mu=.5, fmax=None)['feasible']
        else:
            assert max(result['fn']) < .3
