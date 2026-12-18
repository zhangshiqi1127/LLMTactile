"""Decode XHand SDK force vectors from the LeRobot 1972-value state.

The delivered XHand Python SDK specifies raw PXSR_ForceData / 10 -> N. Values
remain in the sensor frame; these vectors are not yet object-normal forces.
"""
import numpy as np

FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
FINGER_STRIDE = 384
TACTILE_START = 52
TAXELS = 120


def decode_sdk_forces(calc_force, taxel_force):
    """Convert one SDK sample or a batch, keeping sensor-axis vectors."""
    # Promote SDK values before dividing. A float32 2 / 10 becomes slightly
    # larger than the float64 0.2 N contact threshold after promotion.
    calc = np.asarray(calc_force, dtype=np.float64)
    raw = np.asarray(taxel_force, dtype=np.float64)
    if calc.ndim < 2 or calc.shape[-2:] != (5, 3) or raw.shape != calc.shape[:-2] + (5, TAXELS, 3):
        raise ValueError('calc_force must be (...,5,3) and taxel_force (...,5,120,3)')
    if not np.isfinite(calc).all() or not np.isfinite(raw).all():
        raise ValueError('SDK force vectors must be finite')
    return dict(calc_force_sensor_N=calc/10., taxel_force_sensor_N=raw/10.)


def decode_canonical_state(state):
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (TACTILE_START + len(FINGERS)*FINGER_STRIDE,):
        raise ValueError('expected the canonical 1972-value LeRobot state')
    if not np.isfinite(state).all():
        raise ValueError('nonfinite LeRobot state')
    blocks = state[TACTILE_START:].reshape(len(FINGERS), FINGER_STRIDE)
    forces = decode_sdk_forces(blocks[:, :3], blocks[:, 24:].reshape(len(FINGERS), TAXELS, 3))
    return dict(fingers=FINGERS, **forces, sensor_temperature=blocks[:, 3].copy(),
                source='XHand SDK PXSR_ForceData; sensor-frame values divided by 10')


def project_normal_force(calc_force_sensor_N, normal_sensor, bias_sensor_N):
    """Project onto explicitly calibrated per-finger sensor-frame normals.

    Supports one sample or a time series with shape (..., 5, 3). The result is
    signed; no normal direction, bias, contact threshold, or force clamp is assumed.
    """
    force = np.asarray(calc_force_sensor_N, dtype=float)
    normal = np.asarray(normal_sensor, dtype=float)
    bias = np.asarray(bias_sensor_N, dtype=float)
    if force.ndim < 2 or force.shape[-2:] != (5, 3) or normal.shape != (5, 3) or bias.shape != (5, 3):
        raise ValueError('force must be (...,5,3); normal and bias must be (5,3)')
    if not (np.isfinite(force).all() and np.isfinite(normal).all() and np.isfinite(bias).all()):
        raise ValueError('force, normal and bias must be finite')
    if not np.allclose(np.linalg.norm(normal, axis=-1), 1, atol=1e-5):
        raise ValueError('sensor-frame normal vectors must have unit length')
    return np.sum((force-bias)*normal, axis=-1)


def sensor_z_component(calc_force_sensor_N, bias_sensor_N):
    """Return bias-corrected sensor Z; normal-force interpretation is unverified."""
    force = np.asarray(calc_force_sensor_N, dtype=float)
    bias = np.asarray(bias_sensor_N, dtype=float)
    if force.ndim < 2 or force.shape[-2:] != (5, 3) or bias.shape != (5, 3):
        raise ValueError('force must be (...,5,3); bias must be (5,3)')
    if not np.isfinite(force).all() or not np.isfinite(bias).all():
        raise ValueError('force and bias must be finite')
    return (force-bias)[..., 2]


def summarize_audit(path):
    """Summarize saved observation-audit samples, without accessing hardware."""
    from pathlib import Path
    files = sorted(Path(path).glob('audit_*.npz'))
    if not files:
        raise ValueError('no audit_*.npz files')
    rows, start_ns = [], []
    for file in files:
        with np.load(file) as archive:
            decoded = decode_canonical_state(archive['robot_state'])
            start_ns.append(int(archive['capture_start_monotonic_ns']))
        vectors = decoded['taxel_force_sensor_N']
        rows.append(dict(peak=np.linalg.norm(vectors, axis=2).max(axis=1),
                         calc=decoded['calc_force_sensor_N']))
    peak = np.stack([r['peak'] for r in rows])
    calc = np.stack([r['calc'] for r in rows])
    intervals = np.diff(start_ns)/1e9
    return dict(frames=len(files), fingers=list(FINGERS),
                nonzero_frames=(peak > 0).sum(axis=0).tolist(),
                max_taxel_vector_N=peak.max(axis=0).tolist(),
                max_calc_abs_by_axis_N=np.abs(calc).max(axis=0).tolist(),
                median_capture_interval_s=float(np.median(intervals)) if len(intervals) else None,
                note='Sensor-frame readings; calc-force vector and per-taxel vector are distinct quantities.')


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit_directory')
    args = parser.parse_args()
    print(json.dumps(summarize_audit(args.audit_directory), indent=2))
