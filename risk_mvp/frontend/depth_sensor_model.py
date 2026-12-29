"""Optional RGB-aligned simulation depth perturbation; never applied to real frames."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np


def apply_depth_model(depth_m, profile, rng):
    """Quantize valid depth and add a measured-range spatial-noise proxy in metres.

    Invalid values and the validity mask are preserved.  A single recorded frame
    cannot identify temporal noise or a transferable model for missing pixels.
    """
    source = np.asarray(depth_m)
    depth = np.asarray(source, dtype=np.float64).copy()
    valid = np.isfinite(depth) & (depth > 0.)
    step = float(profile['depth_quantization_m'])
    if not np.isfinite(step) or step <= 0:
        raise ValueError('depth_quantization_m must be positive')
    noise = profile.get('spatial_noise_candidate')
    if noise is not None:
        sigma = float(noise['sigma_m'])
        lo, hi = map(float, noise['observed_depth_range_m'])
        if not np.isfinite([sigma, lo, hi]).all() or sigma < 0 or not 0 < lo < hi:
            raise ValueError('invalid spatial noise candidate')
        eligible = valid & (depth >= lo) & (depth <= hi)
        depth[eligible] += rng.normal(0., sigma, size=int(eligible.sum()))
    # Keep positive measurements positive rather than inventing invalid pixels.
    depth[valid] = np.maximum(step, np.rint(depth[valid] / step) * step)
    return depth.astype(source.dtype if np.issubdtype(source.dtype, np.floating) else np.float64)


def load_profile(path):
    data = json.loads(Path(path).read_text())
    if data.get('schema') != 'aligned_depth_candidate_v1':
        raise ValueError('unsupported depth profile')
    return data


@contextmanager
def patch_simulated_depth(profile, seed=0):
    """Opt in to candidate depth for depth_obs.locate, leaving real capture untouched."""
    from risk_mvp.frontend import depth_obs

    original = depth_obs.render_depths
    cameras = tuple(depth_obs.CAMERAS)
    seeds = np.random.SeedSequence(seed).spawn(len(cameras))
    rngs = {name: np.random.default_rng(s) for name, s in zip(cameras, seeds)}

    def render_depths(scene, views):
        depths = original(scene, views)
        if len(depths) != len(cameras):
            raise ValueError('unexpected simulated camera count')
        return [apply_depth_model(depth, profile['cameras'][name], rngs[name])
                for name, depth in zip(cameras, depths)]

    depth_obs.render_depths = render_depths
    try:
        yield
    finally:
        depth_obs.render_depths = original
