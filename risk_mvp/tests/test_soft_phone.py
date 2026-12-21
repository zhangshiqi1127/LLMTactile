import json

import numpy as np

from risk_mvp.frontend import phone15 as P, soft_phone as S


def test_material_from_manifest():
    m = S.material('ph_sponge')
    assert abs(m['E']-18000) < 1 and m['nu'] == .22 and m['tau_pct'] == 10.
    assert all(S.material(s)['tau_pct'] == 10. for s in P.SOFT_IDS)


def test_sweep_args_give_thumb_targets():
    T = [.5, 2., 8.]
    mid, fac = S.sweep_args(T, 3)
    g = S.goals(mid, fac, 3)
    assert np.allclose(g['thumb'], T) and np.allclose(g['index'], np.array(T)/2) and np.allclose(g['middle'], np.array(T)/2)
    mid, fac = S.sweep_args(T, 2)
    g = S.goals(mid, fac, 2)
    assert np.allclose(g['thumb'], T) and np.allclose(g['index'], T, rtol=.011) and 'middle' not in g


def test_rigid_thumb_and_env_list(tmp_path):
    def att(thumb, fm=True, outcome='held'):
        a = dict(outcome=outcome, touch=True, forces_used=dict(thumb=9., index=9.))
        if fm:
            a['force_module'] = dict(final_forces=dict(thumb=thumb, index=thumb/2))
        return a
    recs = [dict(object='ph_sponge', attempts=[att(1.), att(3.)]), dict(object='ph_sponge', attempts=[att(2.)]),
            dict(object='ph_sponge', attempts=[att(99., outcome='never_touched')]),
            dict(object='ph_apple', attempts=[att(50.)])]
    for m in ('translator', 'grade_table'):
        (tmp_path/f'{m}_train').mkdir()
        (tmp_path/f'{m}_train'/'results.json').write_text(json.dumps(dict(records=recs)))
    assert S.rigid_thumb(tmp_path/'translator_train', 'ph_sponge') == 2.
    assert S.rigid_thumb(tmp_path/'astra_x4_train', 'ph_sponge') is None
    envs = S.env_list(tmp_path, 'ph_sponge', reps=2)
    assert [t for _, t in envs[:len(S.SWEEP_N)]] == list(S.SWEEP_N)
    assert [l for l, _ in envs[len(S.SWEEP_N):]] == ['grade_table']*2+['translator']*2


def test_diag_configs_are_soft_grasp_flags():
    src = (S.ROOT/'risk_mvp/soft_grasp.py').read_text()
    for args in S.DIAG_CONFIGS.values():
        for x in args:
            if x.startswith('--'):
                assert f"'{x}'" in src, x
    assert "'servo'" in src and S.DIAG_CONFIGS['base'] == []
