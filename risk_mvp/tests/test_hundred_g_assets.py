"""离线读取训练资产和合成凸块，不启动仿真或执行策略。"""
from itertools import product

import numpy as np
import pytest
import trimesh

from risk_mvp.frontend import hundred_g_assets as A


def test_two_training_objects_only(monkeypatch):
    assert set(A.IDS) == {"ds_ext_008_plastic_bowl", "g_porcelain_coupe"}
    assert len(A.IDS) == 2
    assert A.PLASTIC in A.W.train()
    assert A.CHINA not in A.D.catalog()
    # 原训练碗仍使用已验证的网格，不能借此开放其它训练物体或测试物体。
    sentinel = object()
    monkeypatch.setattr(A, "_original_inputs", lambda oid: sentinel)
    assert A.inputs(A.PLASTIC) is sentinel
    for oid in ("ds_new_12", "h_big_cookie", "h_ss_webcam"):
        with pytest.raises(ValueError):
            A.inputs(oid)


def test_restore_porcelain_and_open_top(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ROOT", tmp_path)
    A.restore()
    spec = A.K.read(A.META)
    items, path = A.inputs(A.CHINA)
    assert path == tmp_path / "assets" / A.CHINA / A.MESH
    assert set(items) == {A.CHINA}
    assert items[A.CHINA]["mass_kg"] == pytest.approx(spec["volume_m3"] * spec["density_kg_m3"])
    assert items[A.CHINA]["mu"] == pytest.approx(spec["mu"])
    for name, expected in spec["files"].items():
        assert A.K.digest(path.parent / name) == expected

    mesh = trimesh.load(path, force="mesh", process=False)
    np.testing.assert_allclose(mesh.extents, spec["extents_m"], atol=1e-6)
    np.testing.assert_allclose(mesh.extents[:2], [0.208234, 0.209341], atol=1e-6)
    # 由 XY 平面上的重心坐标求中心竖线与三角面的最高交点；无需 rtree。
    a, b, c = mesh.triangles.transpose(1, 0, 2)
    origin = mesh.bounds.mean(0)
    edges = np.stack(((b - a)[:, :2], (c - a)[:, :2]), axis=2)
    keep = np.abs(np.linalg.det(edges)) > 1e-14
    delta = (origin - a[keep])[:, :2]
    uv = np.linalg.solve(edges[keep], delta[:, :, None])[:, :, 0]
    hit = (uv >= -1e-7).all(1) & (uv.sum(1) <= 1 + 1e-7)
    assert hit.any()
    z = a[:, 2][keep] + uv[:, 0] * (b - a)[keep, 2] + uv[:, 1] * (c - a)[keep, 2]
    assert mesh.bounds[1, 2] - z[hit].max() > 0.5 * mesh.extents[2]

    # 只补缺失文件，发现损坏的本地文件必须停止。
    (path.parent / "visual_geometry.mtl").unlink()
    A.restore()
    assert A.K.digest(path.parent / "visual_geometry.mtl") == spec["files"]["visual_geometry.mtl"]
    path.write_text("changed")
    with pytest.raises(ValueError):
        A.restore()
    assert path.read_text() == "changed"


def test_cavity_depth_open_closed_and_missing_bottom():
    center = np.array([0.3, -0.16, 0.25])

    def block(xmin, xmax, zmin, zmax):
        return center + np.array(list(product((xmin, xmax), (-0.05, 0.05), (zmin, zmax))))

    base = block(-0.05, 0.05, -0.04, -0.03)
    walls = [block(-0.05, -0.04, -0.04, 0.04), block(0.04, 0.05, -0.04, 0.04)]
    assert A.cavity_depth([base, *walls], center) == pytest.approx(0.07)
    cover = block(-0.05, 0.05, 0.03, 0.04)
    assert A.cavity_depth([*walls, base, cover], center) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        A.cavity_depth(walls, center)
