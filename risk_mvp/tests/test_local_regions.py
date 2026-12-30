"""仅检查合成点云的局部几何，不运行策略、仿真或机器人。"""
import numpy as np
import trimesh

from risk_mvp.frontend import surface_cloud
from risk_mvp.frontend.local_regions import regions


def cloud(mesh):
    return surface_cloud.observations(
        "synthetic",
        [dict(layout=0, yaw_deg=23.0)],
        61001,
        surface_cloud.sample_surface(mesh),
        surface_cloud.environment({}),
        [np.array([-0.49, -0.13, 0.26])],
    )[0]


def test_straight_thin_wall_no_paired_samples():
    # 只有单面点，沿长边连续，且相邻射线上没有配对的另一侧点。
    mesh = trimesh.Trimesh(
        vertices=[[-0.06, 0, -0.03], [0.06, 0, -0.03], [0.06, 0, 0.03], [-0.06, 0, 0.03]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    obs = cloud(mesh)
    found = regions(obs)
    assert found
    normal = np.array([-np.sin(np.deg2rad(23.0)), np.cos(np.deg2rad(23.0)), 0.0])
    assert any(abs(r["axis"] @ normal) > 0.95 and r["top_z"] > 0.28 for r in found)
    for r in found:
        assert 0 < r["confidence"] <= 1 and r["span"] > 0
        assert abs(r["axis"] @ r["tangent"]) < 1.0e-6
        assert np.isclose(np.linalg.norm(r["axis"]), 1)
        assert r["top_z"] > r["center"][2]


def test_closed_solid_has_no_local_wall():
    assert regions(cloud(trimesh.creation.box((0.12, 0.10, 0.075)))) == []
