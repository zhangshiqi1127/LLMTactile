"""Run simulated depth localization with an explicitly selected candidate profile.

Example:
  .venv/bin/python scripts/depth_matched_locate.py --profile PROFILE --seed 42 \\
      --entry x5 -- depth -- locate --split train --objects OBJECT --out OUTPUT
Only the simulated depth rendering function is patched; real capture is unchanged.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ur7e_xhand_sim'))
from risk_mvp.frontend.depth_sensor_model import load_profile, patch_simulated_depth  # noqa: E402


def write_run_metadata(out, profile_path, seed, entry):
    """Do not mix cached estimates made with a different depth profile or seed."""
    out = Path(out)
    marker = out / 'depth_matching.json'
    meta = {'schema': 'simulated_depth_matching_run_v1',
            'profile_sha256': hashlib.sha256(Path(profile_path).read_bytes()).hexdigest(),
            'profile': str(profile_path), 'noise_seed': seed, 'entry': entry}
    if marker.exists():
        previous = json.loads(marker.read_text())
        if any(previous.get(k) != meta[k] for k in ('schema', 'profile_sha256', 'noise_seed', 'entry')):
            raise ValueError('output directory uses a different depth profile, seed, or entry')
    elif (out / 'estimates.json').exists():
        raise ValueError('existing estimates have no depth matching metadata; use a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--entry', choices=('depth_obs', 'x5'), default='depth_obs')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    rest = args.arguments
    if rest and rest[0] == '--':
        rest = rest[1:]
    if (args.entry == 'depth_obs' and (not rest or rest[0] != 'locate') or
            args.entry == 'x5' and (not rest or rest[0] != 'depth' or 'locate' not in rest)):
        parser.error('only simulated depth locate is supported')
    if '--out' not in rest or rest.index('--out') + 1 >= len(rest):
        parser.error('locate requires --out')
    profile = load_profile(args.profile)
    write_run_metadata(rest[rest.index('--out') + 1], args.profile, args.seed, args.entry)
    with patch_simulated_depth(profile, args.seed):
        if args.entry == 'x5':
            from risk_mvp.frontend import x5
            x5.main(rest)
        else:
            from risk_mvp.frontend import depth_obs
            depth_obs.main(rest)


if __name__ == '__main__':
    main()
