#!/usr/bin/env python3
"""Check LFS archive integrity, manifest coverage, and optional extracted paths."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from phone_policy import apply_contacts, apply_damage_ranking, apply_phone_policy
from phone_updates import ASSETS, apply_updates

root = Path(__file__).resolve().parents[2]
release = root / 'dataset_release' / '51'
archive = release / 'dataset_51_assets_parameters_v1.zip'
parser = argparse.ArgumentParser()
parser.add_argument('--extracted', action='store_true', help='also check extracted asset paths exist')
parser.add_argument('--export', type=Path, help='write a new ZIP with the current manifests, leaving the source archive intact')
args = parser.parse_args()
expected = (release / 'dataset_51_assets_parameters_v1.sha256').read_text().split()[0]
with archive.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
if digest != expected:
    raise SystemExit('SHA-256 mismatch (if this is a Git LFS pointer, run git lfs pull)')
manifest = json.loads((release / 'manifest.json').read_text())
assert manifest == json.loads((root/'docs/dataset_51_confirmed_v1.json').read_text())
objects = manifest['objects']
contacts = json.loads((release/'interaction_candidates.json').read_text())
damage = json.loads((release/'phone_damage.json').read_text())
assert contacts['manifest_sha256']==hashlib.sha256((release/'manifest.json').read_bytes()).hexdigest()
for item in contacts['objects'].values():
    params = next(o['parameters'] for o in objects if o['id']==item['dataset_id'])
    assert item['damage_force_N']==params['damage_force_N']['value']
    assert item['selected']['friction']==(params['xhand_contact_friction'] or params['reference_friction'])['value']
assert len(objects) == len({o['id'] for o in objects}) == 51
assert all(o['parameters'].get('damage_force_N') for o in objects)
snapshot = Path(manifest['root_path'])
with zipfile.ZipFile(archive) as z:
    bad = z.testzip()
    if bad:
        raise SystemExit(f'corrupt ZIP member: {bad}')
    # The SHA-pinned archive is immutable. Reconstruct the current release from
    # its two original manifests and the tracked replacement assets.
    replacements = {}
    for key in ('docs/dataset_51_confirmed_v1.json', 'docs/dataset_51_phone_reconstruction_v1.json'):
        packed = json.loads(z.read(key))
        apply_updates(packed)
        apply_phone_policy(packed, manifest['phone_integration']['simulation_policy']['soft_ids'])
        if 'confirmed' in key:
            apply_contacts(packed, contacts, damage)
        current = manifest if 'confirmed' in key else json.loads((root/key).read_text())
        assert packed == current, f'unexpected difference in {key}'
        replacements[key] = json.dumps(current, ensure_ascii=False, indent=2).encode() + b'\n'
    snapshot_manifest = 'risk_mvp/assets/phone_capture_dataset_v1/dataset_manifest.json'
    reconstruction = 'docs/dataset_51_phone_reconstruction_v1.json'
    assert z.read(snapshot_manifest) == z.read(reconstruction), 'source archive has inconsistent copies'
    replacements[snapshot_manifest] = replacements[reconstruction]
    ranking = json.loads(z.read('docs/dataset_51_damage_confirmed_v1.json'))
    apply_damage_ranking(ranking, manifest, damage)
    assert ranking == json.loads((release/'damage-ranking.json').read_text())
    rankfile = 'docs/dataset_51_damage_confirmed_v1.json'
    replacements[rankfile] = (root/rankfile).read_bytes()
    assert ranking == json.loads(replacements[rankfile])
    rank_md='docs/dataset_51_damage_confirmed_v1.md'
    replacements[rank_md]=(root/rank_md).read_bytes()
    assert [s for s in replacements[rank_md].splitlines() if s.startswith(b'|')] == [s for s in (release/'damage-ranking.md').read_bytes().splitlines() if s.startswith(b'|')]
    additions = {}
    for item in manifest['phone_integration']['asset_files']:
        name = item['path']
        if Path(name).is_relative_to(ASSETS):
            assert name not in z.namelist() and name not in additions
            additions[name] = (root/name).read_bytes()
            content = additions[name]
        else:
            content = z.read(name)
        assert hashlib.sha256(content).hexdigest() == item['sha256'], name
        if args.extracted:
            assert (root/name).read_bytes() == content, f'stale phone asset: {name}'
    names = set(z.namelist()) | set(additions)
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
    if args.export:
        target = args.export
        checksum = target.with_suffix('.sha256')
        if target.suffix != '.zip' or target.exists() or checksum.exists():
            raise SystemExit('Choose an unused .zip path and checksum name')
        report = 'docs/dataset_51_phone_reconstruction_v1.md'
        replacements[report] = (root/report).read_bytes()
        for filename in ('manifest.json', 'damage-ranking.json', 'damage-ranking.md', 'README.md', 'interaction_candidates.json', 'phone_damage.json'):
            path = release / filename
            name = path.relative_to(root).as_posix()
            assert name not in names
            additions[name] = path.read_bytes()
        additions['docs/phone19_parameters.md'] = (root/'docs/phone19_parameters.md').read_bytes()
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, 'x') as out:
            for entry in z.infolist():
                name = entry.filename
                if name in replacements:
                    out.writestr(copy.copy(entry), replacements[name])
                else:
                    with z.open(entry) as src, out.open(copy.copy(entry), 'w') as dst:
                        shutil.copyfileobj(src, dst, 1024*1024)
            for name, content in additions.items():
                out.writestr(name, content, compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(target) as out:
            assert out.testzip() is None and out.namelist() == z.namelist() + list(additions)
            for name, content in (replacements | additions).items():
                assert out.read(name) == content, name
            for entry in z.infolist():
                if entry.filename not in replacements:
                    assert out.getinfo(entry.filename).CRC == entry.CRC, entry.filename
        with target.open('rb') as f:
            sha = hashlib.file_digest(f, 'sha256').hexdigest()
        checksum.write_text(f'{sha}  {target.name}\n')
        print('Exported and verified', target)
print('PASS: base ZIP + tracked replacements, SHA-256, ZIP CRC, 51 unique objects, damage candidates and asset paths')
if args.extracted:
    print('Extracted asset paths exist. All 19 phone bundles checked byte-for-byte.')
