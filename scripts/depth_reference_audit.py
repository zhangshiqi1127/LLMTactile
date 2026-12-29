"""Compare a recorded RGB-aligned depth sample with the same simulator pose.

The result is an opt-in, single-frame candidate, not a calibrated temporal model.
Example: .venv/bin/python scripts/depth_reference_audit.py \
    --reference outputs/camera_reference_20261229 --out outputs/depth_match_20261229
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ur7e_xhand_sim'))
from risk_mvp.frontend.depth_sensor_model import apply_depth_model  # noqa: E402

NAMES = ('Front', 'Left', 'Right')
KEYS = {'Front': 'scene_front', 'Left': 'scene_left', 'Right': 'wrist'}
# Same central 20 cm square and nominal table height used in the reference bundle.
X_RANGE = (-.52, -.32)
Y_RANGE = (-.30, -.10)
TABLE_Z = .2


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(reference, out):
    from environment import Sandbox
    state = json.loads((reference / 'sample/robot_state.json').read_text())
    scene = Sandbox(out, render=False)
    scene.robot.set_dofs_position(np.asarray(state['q_rad']), scene.arm_indices, zero_velocity=True)
    scene.render_enabled = True
    scene.render(force_render=True)  # includes the current wrist camera pose
    depths, views = {}, {}
    for name, cam in [('Front', scene.camera), ('Left', scene.rear_camera), ('Right', scene.wrist_camera)]:
        depths[name] = scene.array(cam.render(rgb=False, depth=True, force_render=True)[1]).reshape(480, 640)
        views[name] = {'T_world_opengl_camera': np.asarray(cam.transform, float).tolist(),
                       'K': np.asarray(cam.intrinsics, float).tolist()}
    np.savez_compressed(out / 'sim_depth.npz', **depths)
    (out / 'sim_views.json').write_text(json.dumps(views, indent=2) + '\n')
    scene.scene.destroy()


def rays(view, pixel_offset):
    K = np.asarray(view['K'], float)
    transform = np.asarray(view['T_world_opengl_camera'], float)
    rot = transform[:3, :3] @ np.diag([1., -1., -1.])
    v, u = np.indices((480, 640))
    optical = np.stack([(u + pixel_offset - K[0, 2]) / K[0, 0],
                        (v + pixel_offset - K[1, 2]) / K[1, 1],
                        np.ones_like(u)], axis=-1)
    return optical @ rot.T, transform[:3, 3]


def robust_sigma(data):
    data = np.asarray(data)
    return float(1.4826 * np.median(np.abs(data - np.median(data))))


def plane(points):
    center = points.mean(axis=0)
    _, _, basis = np.linalg.svd(points - center, full_matrices=False)
    return center, basis[-1]


def residual(depth, directions, pos, center, normal):
    # Signed distance to one fitted plane; local median removes its smooth tilt.
    signed = (directions @ normal) * depth + (pos - center) @ normal
    return signed - median_filter(signed, size=5, mode='nearest')


def save_comparison(path, name, mask, real_r, ideal_r, matched_r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows, cols = np.nonzero(mask)
    region = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, label, data in zip(axes, ['Real sample', 'Simulation: ideal', 'Simulation: candidate'],
                               [real_r, ideal_r, matched_r]):
        visual = np.where(mask, data * 1000., np.nan)[region]
        im = ax.imshow(visual, cmap='RdBu_r', vmin=-3., vmax=3.)
        ax.set_title(label)
        ax.axis('off')
    fig.colorbar(im, ax=axes, label='Local plane residual (mm)', shrink=.8)
    fig.suptitle(f'{name}: shared tabletop, single frame')
    fig.savefig(path, dpi=140)
    plt.close(fig)


def build_candidate(reference, out):
    sim = np.load(out / 'sim_depth.npz')
    views = json.loads((out / 'sim_views.json').read_text())
    result = {'schema': 'aligned_depth_candidate_v1',
              'status': 'experimental_single_frame',
              'source': 'camera_reference_20261229/sample, one RGB-aligned frame per camera',
              'limitations': ['No independent held-out capture or temporal noise measurement.',
                              'No missing-pixel model, multi-camera correction, or depth bias correction.',
                              'Right has insufficient matching table pixels for noise fitting.',
                              'Left was physically moved after its current fixed extrinsic was measured.'],
              'cameras': {}}
    report = {'reference': str(reference), 'sim_sample': str(out / 'sim_depth.npz'), 'cameras': {}}
    for name in NAMES:
        info = json.loads((reference / 'cameras' / f'{name}.json').read_text())
        scale = float(info['depth_scale_m_per_unit'])
        path = reference / 'sample' / f'{name}_depth_aligned.png'
        real = np.asarray(Image.open(path), dtype=np.float64) * scale
        simulated = np.asarray(sim[name], dtype=np.float64)
        assert real.shape == simulated.shape == (480, 640)
        ds, pos = rays(views[name], .5)  # Genesis uses pixel centres.
        dr, _ = rays(views[name], 0.)  # RealSense pixel coordinates.
        world_sim = ds * simulated[..., None] + pos
        roi = ((world_sim[..., 0] > X_RANGE[0]) & (world_sim[..., 0] < X_RANGE[1]) &
               (world_sim[..., 1] > Y_RANGE[0]) & (world_sim[..., 1] < Y_RANGE[1]) &
               (np.abs(world_sim[..., 2] - TABLE_Z) < .01) & np.isfinite(simulated))
        valid = np.isfinite(real) & (real > 0)
        world_real = dr * real[..., None] + pos
        plausible = roi & valid & (np.abs(world_real[..., 2] - TABLE_Z) < .05)
        interior = binary_erosion(plausible, iterations=2, border_value=0)
        columns = np.indices(real.shape)[1]
        train = interior & (columns < 320)
        test = interior & (columns >= 320)
        # If one half misses the region, split its actual width instead.
        if interior.sum() and min(train.sum(), test.sum()) < 100:
            mid = float(np.median(columns[interior]))
            train = interior & (columns < mid)
            test = interior & (columns >= mid)
        summary = {'source_sha256': digest(path), 'aligned_valid_fraction_full_image': float(valid.mean()),
                   'expected_common_table_pixels': int(roi.sum()),
                   'missing_fraction_expected_table': float((roi & ~valid).sum() / roi.sum()) if roi.any() else None,
                   'plausible_table_pixels': int(plausible.sum()), 'train_pixels': int(train.sum()),
                   'heldout_spatial_pixels': int(test.sum())}
        profile = {'reference_depth_sha256': digest(path), 'depth_quantization_m': scale,
                   'spatial_noise_candidate': None}
        if min(train.sum(), test.sum()) >= 100:
            center, normal = plane(world_real[train])
            real_r = residual(real, dr, pos, center, normal)
            ideal_r = residual(simulated, ds, pos, center, normal)
            target = robust_sigma(real_r[train])
            observed = np.quantile(real[train], [.05, .95])
            observed = [float(x) for x in observed]
            # The fixed seed makes the coarse search and its result reproducible.
            candidates = np.linspace(0., .003, 121)
            def evaluate(sigma, seed):
                trial = {'depth_quantization_m': scale, 'spatial_noise_candidate':
                         {'sigma_m': float(sigma), 'observed_depth_range_m': observed}}
                depth = apply_depth_model(simulated, trial, np.random.default_rng(seed))
                return robust_sigma(residual(depth, ds, pos, center, normal)[train])
            scores = [abs(evaluate(s, 20261229) - target) for s in candidates]
            sigma = float(candidates[int(np.argmin(scores))])
            profile['spatial_noise_candidate'] = {'sigma_m': sigma, 'observed_depth_range_m': observed,
                                                   'kind': 'independent_gaussian_spatial_proxy'}
            matched = apply_depth_model(simulated, profile, np.random.default_rng(20261230))
            matched_r = residual(matched, ds, pos, center, normal)
            save_comparison(out / f'{name.lower()}_table_residual.png', name, interior, real_r, ideal_r, matched_r)
            summary.update({'fitted_depth_sigma_mm': sigma * 1000.,
                            'fitted_depth_range_m': observed,
                            'local_plane_residual_mad_mm': {
                                'train_real': target * 1000., 'holdout_real': robust_sigma(real_r[test]) * 1000.,
                                'holdout_sim_ideal': robust_sigma(ideal_r[test]) * 1000.,
                                'holdout_sim_candidate': robust_sigma(matched_r[test]) * 1000.},
                            'median_real_minus_sim_depth_mm_in_plausible_table':
                                float(np.median((real - simulated)[interior]) * 1000.)})
        result['cameras'][KEYS[name]] = profile
        report['cameras'][name] = summary
    (out / 'candidate_profile.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    (out / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reuse-render', action='store_true', help='Use previously saved sim_depth.npz and sim_views.json')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.reuse_render:
        render(args.reference, args.out)
    print(json.dumps(build_candidate(args.reference, args.out), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
