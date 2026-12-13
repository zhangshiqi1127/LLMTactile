"""Task censor-B: the new rigid objects' thresholds, A1 partitions and the 48-split groups (no simulation)."""
import json

import numpy as np
import pytest

from risk_mvp.frontend import censor_b as B, x5


def test_scenario_range_layouts():
    assert B.scenario_range([5, 20]) == (5., 20.)
    assert B.scenario_range(dict(min=12, max=50)) == (12., 50.)
    assert B.scenario_range(dict(value=[10, 40], note='candidate')) == (10., 40.)
    assert B.scenario_range('5–20 N') == (5., 20.)
    assert B.scenario_range(dict(per_region_N=dict(low=3, high=9))) == (3., 9.)
    with pytest.raises(ValueError):
        B.scenario_range([20, 5])


@pytest.mark.skipif(not B.A1_SUMMARY.exists(), reason='A1 sheets not in this checkout')
def test_install_thresholds_partitions_and_groups(tmp_path, monkeypatch):
    from risk_mvp import appearance as A, objects as O
    from risk_mvp.frontend import harness as H, stereo_loc as S
    for mod, names in ((H, ['SPLITS']), (S, ['OBJECTS', 'CARVE_XY_M', 'CARVE_TOP_M']), (A, ['canonical_partition'])):
        for n in names:                                   # install changes them for the process: restore after
            v = getattr(mod, n)
            monkeypatch.setattr(mod, n, dict(v) if isinstance(v, dict) else v)
    monkeypatch.setattr(O, 'CATALOG', {k: dict(v) for k, v in O.CATALOG.items()})
    monkeypatch.setattr(O, 'CATEGORIES', dict(O.CATEGORIES))
    ready = x5.readiness()
    new = x5.new_ids(ready)
    review = {o: dict(mass_g=dict(value=100.), damage=dict(scenario_force_N=dict(min=5, max=20+i)))
              for i, o in enumerate(new)}
    p = tmp_path/'review.json'
    p.write_text(json.dumps(review))
    inst = B.install(p)
    assert len(inst['rigid']) == 24 and not any(ready[o]['group'] == B.SOFT_GROUP for o in inst['rigid'])
    summary = json.loads(B.A1_SUMMARY.read_text())
    for o in inst['rigid']:
        assert O.CATEGORIES[O.CATALOG[o]['category']] == (5., 20.+new.index(o))
        part, info = A.canonical_partition(o, tmp_path)          # also with a snapshot directory
        assert info['fingerprint'] == summary[o]['partition']['fingerprint'] == A.fingerprint(part)
        assert np.allclose(part.region_of(part.centers), np.arange(part.k))
    g = B.groups48()
    flat = {o for d in g.values() for tr, va in d.values() for o in tr+va}
    assert len(flat) == 40 and not flat & {o for o in new if ready[o]['group'] == B.SOFT_GROUP}
    assert g['local']['collect'] == (['012_strawberry', '015_peach', '014_lemon'], ['018_plum']) or \
        sorted(g['local']['collect'][0]) == sorted(['012_strawberry', '015_peach', '014_lemon'])
    assert 'new_05' in g['local']['new'][1] and 'new_01' in g['local']['new'][0]
    assert g['deformable']['soft'][1] == ['bread_sesame_ring']
    g2 = B.groups48(new_dir_objects={'new_01'})
    assert g2['local']['new'] == (['new_01'], []) and 'new' not in g2['hard']
