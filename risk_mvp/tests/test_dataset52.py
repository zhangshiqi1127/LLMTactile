"""dataset52.py: the 52 objects, their split, and the mesh choice for the simulation assets (no simulator)."""
import json
import sys
from unittest.mock import patch

import numpy as np
import pytest

from risk_mvp.frontend import dataset52 as D, harness as H, phone15 as P


@pytest.fixture
def clean():
    """install() changes module tables: put them back."""
    from risk_mvp import objects as O
    keep = [(d, dict(d)) for d in (H.SPLITS, H.SPLIT_SEED, O.CATALOG, O.CATEGORIES)]
    scored = H.SCORED_BY_TASK
    yield
    for d, old in keep:
        d.clear()
        d.update(old)
    H.SCORED_BY_TASK = scored


def test_split_covers_52():
    sp, objs = D.split(), D.all_objects()
    train, test = set(sp['d52_train']), set(sp['d52_test'])
    assert (len(sp['d52_train']), len(sp['d52_test'])) == (33, 19) and not train & test
    assert train | test == set(objs) and len(objs) == 52


def test_no_earlier_training_object_is_a_test_object():
    groups = json.loads((D.ROOT/'docs/dataset_48_split.json').read_text())['groups'].values()
    seen = {e['id'] for g in groups for e in g['train']}
    seen |= {e['dataset_id'] for e in json.loads(P.SPLIT_FILE.read_text())['train']}
    objs = D.all_objects()
    for name, want in (('d52_train', True), ('d52_test', False)):
        for sid in D.split()[name]:
            assert (objs[sid]['dataset_id'] in seen) is want, sid


def test_dev_view_hides_the_test_objects(clean, monkeypatch):
    from risk_mvp.frontend import eval_stages
    monkeypatch.delenv('FRONTEND_HOLDOUT', raising=False)
    monkeypatch.setattr(sys, 'argv', list(sys.argv))
    seen = []
    with patch.object(eval_stages, 'main', lambda: seen.append(({k: len(v) for k, v in H.SPLITS.items()},
                                                                H.SPLIT_SEED['train'], sys.argv[1:]))):
        D.main(['dev', '--', 'run', '--split', 'train'])
    assert seen == [(dict(train=33), 0, ['run', '--split', 'train'])]
    assert not set(H.SPLITS['train']) & set(D.split()['d52_test'])


def test_install(clean):
    from risk_mvp import objects as O
    objs = D.install()
    assert len(objs) == 52 and 'd52_test' in H.SCORED_BY_TASK
    assert len(H.SPLITS['phone_train']) == 12 and len(H.SPLITS['d52_train']) == 33
    for sid, e in objs.items():
        assert O.CATEGORIES[O.CATALOG[sid]['category']] == pytest.approx(tuple(sorted(e['damage_N'])))
        assert O.CATALOG[sid]['mass_kg'] == pytest.approx(e['mass_g']/1000)
    from risk_mvp.frontend import censor_c
    assert set(censor_c.phone15_ranges()) == set(objs)
    lay = H.layouts('ds_new_18', 24, 0)
    lo, hi = sorted(objs['ds_new_18']['damage_N'])
    assert all(lo <= r['threshold_N'] <= hi for r in lay)


def test_commands_see_all_52(clean):
    """eval and censor go through phone15.install; the patch is gone afterwards."""
    from risk_mvp.frontend import censor_c, eval_stages
    seen, argv = [], list(sys.argv)
    try:
        with patch.object(eval_stages, 'main', lambda: seen.append((len(H.SPLITS['d52_train']), sys.argv[1:]))):
            D.main(['eval', '--', 'run', '--split', 'd52_train'])
        with patch.object(censor_c, 'main', lambda rest: seen.append((len(P.install()), rest))):
            D.main(['censor', 'run', '--level', '2', '--', 'run'])
    finally:
        sys.argv = argv
    assert seen == [(33, ['run', '--split', 'd52_train']), (52, ['run', '--level', '2', '--', 'run'])]
    assert P.install is D.PHONE_INSTALL and P.phone_objects is D.PHONE_OBJECTS


def _entry(oid, bbox):
    return dict(dataset_id=oid, bbox_mm=bbox, record=dict(id=oid, asset_paths={}))


def test_select_source_prefers_matching_textured_mesh(tmp_path):
    import trimesh
    size = (.04, .05, .1)
    wrong, bare, tex = (tmp_path/f'{n}.glb' for n in ('wrong', 'bare', 'tex'))
    D.plain(trimesh.creation.box(extents=(.08, .05, .1)), (1, 2, 3)).export(str(wrong))
    trimesh.creation.box(extents=size).export(str(bare))
    D.plain(trimesh.creation.box(extents=size), (1, 2, 3)).export(str(tex))
    e = _entry('x', [40., 50., 100.])
    with patch.object(D, 'source_candidates', lambda o: [wrong, bare, tex]):
        r = D.select_source('ds_x', e, tmp_path/'out')
    assert r['source'] == str(tex) and r['textured'] and [t['textured'] for t in r['tried']] == [True, False, True]
    with patch.object(D, 'source_candidates', lambda o: [bare]):
        r = D.select_source('ds_x', e, tmp_path/'out')
    m = trimesh.load(str(tmp_path/'out/ds_x.glb'), force='mesh')
    assert not r['textured'] and D.has_texture(m) and np.allclose(m.extents, size, atol=1e-5)
    with patch.object(D, 'source_candidates', lambda o: [wrong]):
        assert 'error' in D.select_source('ds_x', e, tmp_path/'out')


def test_select_source_primitives(tmp_path):
    import trimesh
    with patch.object(D, 'source_candidates', lambda o: []):
        for oid, bbox in (('056_tennis_ball', [60.]*3), ('new_19', [75., 76., 145.])):
            r = D.select_source('ds_'+oid, _entry(oid, bbox), tmp_path)
            m = trimesh.load(str(tmp_path/f'ds_{oid}.glb'), force='mesh')
            assert 'error' not in r and np.allclose(m.extents*1000, bbox, atol=.5)


def test_clamshell_uses_release_usd(tmp_path):
    import trimesh
    e = D.sim_objects()['ds_new_12']
    path = D.P.resolve(e['record']['asset_paths']['path'])
    if not path.is_file():
        pytest.skip('requires the release asset bundle')
    result = D.select_source('ds_new_12', e, tmp_path)
    assert result['source'] == str(path)
    mesh = trimesh.load(tmp_path/'ds_new_12.glb', force='mesh')
    assert np.allclose(mesh.extents*1000, e['bbox_mm'], atol=.1)
