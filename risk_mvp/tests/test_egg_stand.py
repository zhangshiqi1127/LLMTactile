"""只验证几何与加载参数，不启动仿真。"""
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import ConvexHull
import trimesh as tm

from risk_mvp import egg_stand as E


def test_seated_geometry(tmp_path):
    file = tmp_path/'egg.glb'
    E.assembly().export(file)
    scene = tm.load(file, force='scene')
    assert set(scene.graph.nodes_geometry) == {'egg', 'stand'}

    def vertices(name):
        transform, key = scene.graph[name]
        mesh = scene.geometry[key]
        assert mesh.visual.material.baseColorTexture is not None
        return tm.transform_points(mesh.vertices, transform) * 1000

    # GLB 世界坐标为 Y 向上，最低点位于桌面。检查托缘与鸡蛋凸包的间隙。
    base, egg = vertices('stand'), vertices('egg')
    assert abs(base[:, 1].min()) < .001
    assert np.allclose(np.ptp(base, axis=0), [79, 36, 79], atol=.01)
    assert np.allclose(np.ptp(egg, axis=0), [43, 50, 43], atol=.01)
    assert 7.8 < base[:, 1].max() - egg[:, 1].min() < 7.9
    planes = ConvexHull(egg).equations
    rim = base[base[:, 1] >= egg[:, 1].min()]
    gap = min(np.max(v@planes[:, :3].T + planes[:, 3], axis=1).min() for v in np.array_split(rim, 40))
    assert -.001 < gap < .01


def test_fixed_stand_and_free_egg(monkeypatch):
    gs = SimpleNamespace(morphs=SimpleNamespace(Mesh=dict), materials=SimpleNamespace(Rigid=dict))
    monkeypatch.setitem(sys.modules, 'genesis', gs)
    scene = SimpleNamespace(add_entity=lambda mesh, material: (mesh, material))
    (base, _), (egg, mat) = E.add_egg_on_stand(scene, (.1, -.3, .6), yaw_deg=90)
    assert base['fixed'] and not base['convexify'] and not egg['fixed']
    assert np.allclose(base['pos'], [.1, -.3, .618])
    x,y,z = E.EGG_CENTER
    assert np.allclose(egg['pos'], [.1-y, -.3+x, .6+z])
    assert np.allclose(tm.transformations.quaternion_matrix(egg['quat'])[:3, 0], [0, 0, 1])
    assert mat['rho'] > 0 and mat['friction'] > 0
