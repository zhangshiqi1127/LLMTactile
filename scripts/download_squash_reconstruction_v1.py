#!/usr/bin/env python3
"""Fetch official Squash v1 class properties and one preview mesh per target class."""
import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'risk_mvp/assets/expansion_48/squash_v1'
BASE = 'https://cave.cs.columbia.edu/old/databases/squash'
CLASSES = ['strawberry', 'peach', 'lemon', 'plum', 'banana', 'apple',
           'orange', 'kiwi', 'pear', 'tomato', 'eggplant', 'pepper']


def fetch(url, path):
    req = urllib.request.Request(url, headers={'User-Agent': 'tactile-genesis research'})
    with urllib.request.urlopen(req, timeout=90) as response:
        content = response.read()
    if not content or content[:15].lower().startswith(b'<!doctype html'):
        raise ValueError(f'Invalid response: {url}')
    if path.suffix == '.glb' and content[:4] != b'glTF':
        raise ValueError(f'Not a GLB: {url}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_bytes(content)
    temporary.replace(path)
    return {'url': url, 'path': str(path.relative_to(ROOT)),
            'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    entries = [fetch(f'{BASE}/downloads/class_properties.csv', DEST / 'class_properties.csv'),
               fetch(f'{BASE}/explore/models.json', DEST / 'models.json')]
    catalog = json.loads((DEST / 'models.json').read_text())
    missing = sorted(set(CLASSES) - set(catalog))
    if missing:
        raise ValueError(f'Classes absent: {missing}')
    jobs = [(name, catalog[name][0]) for name in CLASSES]
    def one(item):
        name, identifier = item
        return name, fetch(f'{BASE}/explore/models/{identifier}.glb', DEST / 'models' / f'{identifier}.glb')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        for name, info in executor.map(one, jobs):
            info['class'] = name
            entries.append(info)
            print(f"{name}: {info['bytes']} bytes", flush=True)
    (DEST / 'download_manifest.json').write_text(json.dumps({
        'source': 'https://cave.cs.columbia.edu/repository/Squash/downloads',
        'notice': 'Free to use with attribution; instance-level measurements are not in v1 release.',
        'files': entries,
    }, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
