#!/usr/bin/env python3
"""Check LFS archive integrity, manifest coverage, and optional extracted paths."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[2]
release = root / 'dataset_release' / '51'
archive = release / 'dataset_51_assets_parameters_v1.zip'
parser = argparse.ArgumentParser()
parser.add_argument('--extracted', action='store_true', help='also check extracted asset paths exist')
args = parser.parse_args()
expected = (release / 'dataset_51_assets_parameters_v1.sha256').read_text().split()[0]
with archive.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
if digest != expected:
    raise SystemExit('SHA-256 mismatch (if this is a Git LFS pointer, run git lfs pull)')
manifest = json.loads((release / 'manifest.json').read_text())
objects = manifest['objects']
assert len(objects) == len({o['id'] for o in objects}) == 51
assert all(o['parameters'].get('damage_force_N') for o in objects)
snapshot = Path(manifest['root_path'])
with zipfile.ZipFile(archive) as z:
    bad = z.testzip()
    if bad:
        raise SystemExit(f'corrupt ZIP member: {bad}')
    packed = json.loads(z.read('docs/dataset_51_confirmed_v1.json'))
    assert packed == manifest, 'release and archive manifests differ'
    names = set(z.namelist())
    missing = []
    for obj in objects:
        paths = list(obj.get('asset_paths', {}).items()) + [
            (key, obj.get(key)) for key in ('tetrahedral_candidate_path', 'visual_preview_path')]
        for key, value in paths:
            if not isinstance(value, str):
                continue
            candidates = [snapshot / value, Path(value)]
            if not any(str(p) in names for p in candidates):
                missing.append((obj['id'], key, value, 'archive'))
            if args.extracted and not any((root / p).is_file() for p in candidates):
                missing.append((obj['id'], key, value, 'extracted'))
    if missing:
        raise SystemExit(f'missing asset paths: {missing}')
print('PASS: SHA-256, ZIP CRC, 51 unique objects, damage candidates and referenced asset paths')
if args.extracted:
    print('Extracted paths exist; their bytes have not been compared against the archive.')
