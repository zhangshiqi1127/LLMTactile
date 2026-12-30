"""用合成槽和支座检查表面点云，不加载策略或启动仿真。"""
import numpy as np
import trimesh

from risk_mvp import scene
from risk_mvp.frontend import harness as H
from risk_mvp.frontend import surface_cloud as S


def test_surface_sample_preserves_open_trough():
    # 横截面是 U 形，底面宽 100 mm，侧壁各高 25 mm，上方无盖。
    cross = [(-0.05, 0.0125), (-0.05, -0.0125), (0.05, -0.0125), (0.05, 0.0125)]
    vertices = [(x, y, z) for x, z in cross for y in (-0.03, 0.03)]
    faces = []
    for i in (0, 2, 4):
        faces.extend([[i, i + 1, i + 2], [i + 2, i + 1, i + 3]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    pts = S.sample_surface(mesh)
    assert pts.shape == (8192, 3)
    np.testing.assert_array_equal(pts, S.sample_surface(mesh))
    bottom = np.isclose(pts[:, 2], -0.0125)
    assert abs(bottom.mean() - 2 / 3) < 0.03
    assert np.all(bottom | np.isclose(abs(pts[:, 0]), 0.05))
    assert np.any(bottom & (abs(pts[:, 0]) < 0.01))


def test_environment_excludes_table_under_cube():
    empty = S.environment({})
    assert empty.shape == (32768, 3)
    np.testing.assert_allclose(empty[:, 2], scene.TABLE_TOP_Z)
    info = dict(stand=dict(lift=0.05, box=True, posts=[(0.0, 0.0, 0.05, 0.025)]))
    pts = S.environment(info)
    assert pts.shape == empty.shape
    np.testing.assert_array_equal(pts, S.environment(info))
    z = pts[:, 2] - scene.TABLE_TOP_Z
    radius = np.max(abs(pts[:, :2] - scene.OBJECT_XY), axis=1)
    table = abs(z) <= 1e-7
    top = abs(z - 0.05) <= 1e-7
    side = ~table & ~top
    assert table.any() and top.any() and side.any()
    assert np.all(radius[table] >= 0.025 - 1e-7)
    assert np.all(radius[top] <= 0.025 + 1e-7)
    assert np.all((z[side] > 0) & (z[side] < 0.05))
    np.testing.assert_allclose(radius[side], 0.025, atol=1e-7)


def test_observations_rotate_only_object_and_keep_noise():
    oid, seed = "synthetic", 61001
    local = np.random.default_rng(9).uniform(-0.02, 0.02, (8192, 3))
    env = S.environment({})
    lays = [dict(layout=0, yaw_deg=0.0), dict(layout=1, yaw_deg=90.0)]
    centers = np.array([[-0.50, -0.13, 0.22], [-0.49, -0.14, 0.22]])
    observations = S.observations(oid, lays, seed, local, env, centers)
    assert len(observations) == 2
    for i, obs in enumerate(observations):
        rng = H.rng_for(seed, oid, i, "obs", 0)
        expected_center = centers[i] + rng.normal(0, [0.003, 0.003, 0.002])
        rotated = local if i == 0 else local[:, [1, 0, 2]] * [-1, 1, 1]
        expected_world = rotated + centers[i] + rng.normal(0, 0.0015, local.shape)
        np.testing.assert_allclose(obs["center"], expected_center, atol=1e-7)
        np.testing.assert_allclose(obs["points"] + obs["center"], expected_world, atol=1e-7)
        np.testing.assert_array_equal(obs["env_points"], env)
        assert np.isclose(obs["height"], np.ptp(obs["points"][:, 2]))
        assert obs["attempt"] == 0


def test_observation_digest_covers_all_fields():
    obs = dict(
        center=np.zeros(3), points=np.ones((4, 3)), env_points=np.zeros((5, 3)), height=0.03, attempt=0
    )
    base = S.digest_observations([obs])
    assert base == S.digest_observations([dict(obs)])
    for field in ("center", "points", "env_points", "height", "attempt"):
        changed = dict(obs)
        if field in ("height", "attempt"):
            changed[field] += 1 if field == "attempt" else 1e-7
        else:
            changed[field] = obs[field].copy()
            changed[field].flat[-1] += 1e-7
        assert S.digest_observations([changed]) != base
