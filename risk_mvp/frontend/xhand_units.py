"""XHand PXSR_ForceData is in tenths of a newton for both calc and raw vectors."""
import numpy as np


def sdk_force_N(values):
    """Convert the unscaled XHand driver fields once, before taking norms."""
    return np.asarray(values) / 10.0


def closure_threshold_N(target):
    """Floor only active real-hand resultant thresholds at one SDK count."""
    if not np.isfinite(target) or target < 0:
        raise ValueError(f'Invalid fingertip force target: {target}')
    return max(0.1, float(target))
