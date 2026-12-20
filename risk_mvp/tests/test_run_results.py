import json
from types import SimpleNamespace

import pytest

from risk_mvp.frontend.run_results import results, scan_workspace


def args(source=None):
    return SimpleNamespace(source=source, object='apple', risk=True, locate_only=False,
                           pose_only=False, force_scale=None)


def test_compact_results_and_reuse(tmp_path):
    with results(tmp_path, args()) as (out, info):
        with scan_workspace(out, keep_mesh=False) as work:
            (work/'capture').mkdir()
            for name in ['obs.npz', 'wrist_1.png', 'policy.log', 'object_world.obj']:
                (work/name).touch()
        assert out.parent == tmp_path/'apple'
    assert {p.name for p in out.iterdir()} == {'result.json', 'obs.npz', 'wrist_1.png'}
    with results(tmp_path, args(out/'obs.npz')) as (second, info):
        assert second != out and second.parent == out.parent
        assert info['source'] == str(out/'obs.npz')
    assert json.loads((out/'result.json').read_text())['status'] == 'completed'


def test_failed_scan_keeps_report(tmp_path):
    with pytest.raises(SystemExit):
        with results(tmp_path, args()) as (out, info):
            info['stage'] = 'localization'
            with scan_workspace(out, keep_mesh=True) as work:
                (work/'localization.json').write_text('{}')
                (work/'raw').mkdir()
                raise SystemExit(1)
    assert {p.name for p in out.iterdir()} == {'result.json', 'localization.json'}
    assert json.loads((out/'result.json').read_text())['status'] == 'failed'
