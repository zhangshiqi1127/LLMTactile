import numpy as np
import pytest

from risk_mvp.frontend.depth_sensor_model import apply_depth_model, patch_simulated_depth


PROFILE = {'depth_quantization_m': .001,
           'spatial_noise_candidate': {'sigma_m': .003, 'observed_depth_range_m': [.8, 1.2]}}


def test_depth_noise_is_seeded_and_preserves_invalid_values():
    depth = np.array([[0., np.nan, np.inf, -1., .5], [1., 1., 1., 1., 1.]], dtype=np.float32)
    a = apply_depth_model(depth, PROFILE, np.random.default_rng(4))
    b = apply_depth_model(depth, PROFILE, np.random.default_rng(4))
    c = apply_depth_model(depth, PROFILE, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a[1], c[1])
    np.testing.assert_array_equal(a[0], depth[0])
    np.testing.assert_allclose(a[1] / .001, np.rint(a[1] / .001), atol=1e-4)


def test_noise_is_limited_to_the_observed_distance_range():
    profile = {'depth_quantization_m': .0001,
               'spatial_noise_candidate': {'sigma_m': .02, 'observed_depth_range_m': [.8, 1.2]}}
    depth = np.array([[.5, 1., 1.5]])
    result = apply_depth_model(depth, profile, np.random.default_rng(1))
    assert result[0, 0] == .5 and result[0, 2] == 1.5
    assert result[0, 1] != 1.


def test_sim_only_patch_restores_render_function_even_on_error(monkeypatch):
    from risk_mvp.frontend import depth_obs

    depths = [np.full((2, 2), 1.), np.full((2, 2), .9)]
    original = lambda scene, views: depths
    monkeypatch.setattr(depth_obs, 'render_depths', original)
    profile = {'cameras': {name: PROFILE for name in depth_obs.CAMERAS}}
    with pytest.raises(RuntimeError):
        with patch_simulated_depth(profile, seed=1):
            changed = depth_obs.render_depths(None, None)
            assert not np.array_equal(changed[0], depths[0])
            raise RuntimeError('check cleanup')
    assert depth_obs.render_depths is original


def test_output_cache_rejects_different_profiles_or_untracked_estimates(tmp_path):
    from scripts.depth_matched_locate import write_run_metadata

    profile = tmp_path / 'profile.json'
    profile.write_text('{"version":1}')
    out = tmp_path / 'run'
    write_run_metadata(out, profile, 4, 'depth_obs')
    write_run_metadata(out, profile, 4, 'depth_obs')
    with pytest.raises(ValueError, match='different depth profile'):
        write_run_metadata(out, profile, 5, 'depth_obs')
    profile.write_text('{"version":2}')
    with pytest.raises(ValueError, match='different depth profile'):
        write_run_metadata(out, profile, 4, 'depth_obs')
    old = tmp_path / 'old'
    old.mkdir()
    (old / 'estimates.json').write_text('{}')
    with pytest.raises(ValueError, match='no depth matching metadata'):
        write_run_metadata(old, profile, 4, 'depth_obs')
