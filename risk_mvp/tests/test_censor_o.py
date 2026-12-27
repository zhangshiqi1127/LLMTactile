"""离线测试。用合成图片和模拟回答，不连接模型、不运行仿真。"""
import csv
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from risk_mvp.frontend import censor_o as O


def test_known_inputs():
    rows = O.inputs()
    assert len(rows) == 52
    assert rows['ph_strawberry'] == {'name': '草莓', 'grams': 21.75}
    assert rows['ds_new_18'] == {'name': '小食品盒', 'grams': 100.}
    assert all(set(r) == {'name', 'grams'} and r['grams'] > 0 for r in rows.values())
    assert '单片薯片、空蛋糕纸托' in O.PROMPT
    assert not any(t in O.PROMPT for t in ('尺寸', '阈值', 'mm', '玉米', '冰淇淋脆筒'))


def test_camera_geometry():
    for item in O.D.all_objects().values():
        ext = np.array(item['bbox_mm'])/1000
        views = list(O.cameras(ext))
        axes = []
        for v in views:
            p = np.array(v['pos'])
            a = p/np.linalg.norm(p)
            axes.append(a)
            assert abs(a@v['up']) < 1e-9
            distance = np.linalg.norm(p) - np.abs(a)@ext/2
            assert distance > v['near']
            assert np.max(ext[a == 0]) < 2*distance*np.tan(np.deg2rad(v['fov']/2))
        assert np.allclose(axes, [[0,-1,0], [1,0,0], [0,0,1]])


def test_sheet_order_and_empty_view(monkeypatch):
    monkeypatch.setattr(O.trimesh, 'load', lambda *a, **kw: O.trimesh.creation.box())
    frames = []
    class Scene:
        def __init__(self, **kw):
            pass

        def add_entity(self, mesh):
            assert mesh['fixed']

        def add_camera(self, **kw):
            rgb = np.full((O.SIDE, O.SIDE, 3), 200, np.uint8)
            rgb[50:150, 50:150] = np.eye(3, dtype=np.uint8)[len(frames)]*255
            frames.append(rgb)
            return SimpleNamespace(render=lambda **kw: [rgb])

        def build(self):
            pass

        def destroy(self):
            pass
    gs = SimpleNamespace(Scene=Scene, options=SimpleNamespace(VisOptions=dict), morphs=SimpleNamespace(Mesh=dict))
    sheet = O.render_one(gs, 'object.obj')
    O.check_views(O.N.BOWL, sheet)
    assert np.array_equal(np.asarray(sheet), np.concatenate(frames, axis=1))
    sheet.paste('white', (0, 0, O.SIDE, O.SIDE))
    with pytest.raises(ValueError, match='视角为空'):
        O.check_views('test', sheet)


@pytest.mark.parametrize('grade,conf', [(0,.9), (6,1), ('normal',.9), (True,.9), (3,1.1), (3,-.1)])
def test_bad_output(grade, conf):
    with pytest.raises(ValueError):
        O.parse(json.dumps(dict(grade=grade, confidence=conf)))


def test_ask_resume(tmp_path, monkeypatch):
    root = tmp_path/'run'
    (root/'photos').mkdir(parents=True)
    rows = O.inputs()
    for oid in rows:
        Image.new('RGB', (8, 8)).save(root/'photos'/f'{oid}.png')
    O.K.save(root/'render.json', {o: O.K.digest(root/'photos'/f'{o}.png') for o in rows})
    monkeypatch.setattr(O, 'codex_flags', lambda codex: set())
    monkeypatch.setattr(O, 'preflight', lambda *args, **kw: None)
    calls = []

    def fake(codex, flags, photo, prompt, schema, model, effort, *args, **kw):
        assert prompt == O.PROMPT.format(**rows[photo.stem])
        assert schema == O.SCHEMA
        calls.append(photo.stem)
        return json.dumps(dict(grade=1+len(calls)%5, confidence=.9))
    monkeypatch.setattr(O, 'ask_json', fake)
    O.ask(root)
    O.ask(root)
    assert len(calls) == len(set(calls)) == 52
    assert set(O.K.read(root/'grades5.json')) == set(rows)
    with (root/'comparison.csv').open(encoding='utf-8-sig') as f:
        assert len(list(csv.DictReader(f))) == 52
    (root/'photos/ph_strawberry.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='图片'):
        O.ask(root)
