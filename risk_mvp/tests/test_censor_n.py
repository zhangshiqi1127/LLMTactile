"""七件视觉修复的离线检查，不启动 Genesis，不调用模型。"""
import shutil

import numpy as np
from PIL import Image
import pytest
import trimesh

from risk_mvp.frontend import censor_n as N


def test_mjcf_texture_and_uv(tmp_path):
    xml = tmp_path/'model.xml'
    xml.write_text("""<mujoco><asset>
        <texture name="other" file="wrong.png"/><texture name="t" file="package.png"/>
        <material name="m" texture="t"/></asset>
        <worldbody><body><geom group="3"/><geom group="2" material="m"/></body></worldbody></mujoco>""")
    tex = N.source_image(xml)
    assert tex.name == 'package.png'
    obj = tmp_path/'textured.obj'
    obj.write_text('mtllib textured.mtl\nusemtl material_0\nv 0 0 0\nv 1 0 0\nv 0 1 0\n'
                   'vt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n')
    original = obj.read_bytes()
    Image.new('RGB', (2, 2), 'gray').save(tex)
    N.bind(obj, tex)
    with pytest.raises(ValueError, match='纹理'):
        N.verify_obj(N.PRL[0], obj, [1000, 1000, 0])
    texture = Image.new('RGB', (256, 256), 'red')
    texture.paste('white', (0, 0, 128, 256))
    texture.save(tex)
    N.bind(obj, tex)
    assert N.verify_obj(N.PRL[0], obj, [1000, 1000, 0])['skin_hash'] == N.K.digest(tex)
    assert obj.read_bytes() == original


def test_solid_check(tmp_path):
    source, obj = tmp_path/'solid.obj', tmp_path/'textured.obj'
    m = trimesh.creation.box(extents=[.085, .05, .05])
    m.export(source)
    assert N.solid_jelly(source, [85, 50, 50], obj) == pytest.approx(212.5)
    N.bind(obj, N.DISPLAY_RGB[N.JELLY])
    N.verify_obj(N.JELLY, obj, [85, 50, 50])
    m.update_faces(np.arange(len(m.faces)-1))
    m.export(source)
    with pytest.raises(ValueError, match='实心'):
        N.solid_jelly(source, [85, 50, 50], obj)


@pytest.mark.parametrize('oid', N.PRL+(N.BOWL, N.BOX))
def test_old_gray_renders_rejected(oid):
    with pytest.raises(ValueError, match='颜色'):
        N.check_photo(oid, N.OLD/f'{oid}.png')


def test_private_mesh_paths(tmp_path):
    oid = N.PRL[0]
    before = N.objects.mesh_path(oid)
    with N.visual_assets(tmp_path):
        mesh = N.objects.mesh_path(oid)
        assert mesh.is_relative_to(tmp_path)
        assert N.objects.region_spec(oid)['mesh_path'] == str(mesh)
        with pytest.raises(ValueError):
            N.objects.mesh_path('ph_apple')
    assert N.objects.mesh_path(oid) == before


def test_ask_only_seven_and_resume(tmp_path, monkeypatch):
    from risk_mvp import vlm_query
    from risk_mvp.grasp import vlm_select
    from risk_mvp.frontend import astra_props
    root = tmp_path/'N'
    (root/'photos').mkdir(parents=True)
    colors = {**N.DISPLAY_RGB, N.BOWL: (31, 158, 161), N.PRL[1]: 'blue'}
    for oid in N.IDS:
        Image.new('RGB', (800, 600), colors.get(oid, 'red')).save(root/'photos'/f'{oid}.png')
    N.K.save(root/'render.json', N.photo_checks(root))
    calls = []

    def ask_stub(codex, flags, photo, prompt, *a, **kw):
        calls.append(photo.stem)
        assert prompt == N.C.PROMPT.format(dims='10 x 20 x 30')
        return '{"name":"test","material":"paper","grade":"normal","confidence":0.72}'

    monkeypatch.setattr(N.D, 'install', lambda *a, **kw: {})
    monkeypatch.setattr(astra_props, 'dims_mm', lambda oid: '10 x 20 x 30')
    monkeypatch.setattr(vlm_query, 'preflight', lambda *a, **kw: None)
    monkeypatch.setattr(vlm_query, 'codex_flags', lambda *a: set())
    monkeypatch.setattr(vlm_select, 'ask_json', ask_stub)
    N.ask(root)
    N.ask(root)
    assert calls == list(N.IDS)
    old = N.K.read(N.BASE/'grades.json')
    new = N.K.read(root/'grades.json')
    assert len(new) == 52 and {k for k in old if new[k] != old[k]} == set(N.IDS)
    shutil.copyfile(N.OLD/f'{N.PRL[0]}.png', root/'photos'/f'{N.PRL[0]}.png')
    with pytest.raises(ValueError, match='颜色'):
        N.ask(root)
