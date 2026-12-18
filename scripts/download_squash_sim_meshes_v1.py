#!/usr/bin/env python3
"""Use HTTP range requests to extract only selected official Squash sim meshes."""
import concurrent.futures
import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'risk_mvp/assets/expansion_48/squash_v1'
URL = 'https://cave.cs.columbia.edu/old/databases/squash/downloads/meshes.zip'
CLASSES = ['strawberry', 'peach', 'lemon', 'plum', 'banana', 'apple',
           'orange', 'kiwi', 'pear', 'tomato', 'eggplant', 'pepper']


class RangeReader(io.RawIOBase):
    def __init__(self):
        self.session = requests.Session()
        response = self.session.head(URL, timeout=30)
        response.raise_for_status()
        self.size = int(response.headers['content-length'])
        self.pos = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, n, whence=0):
        self.pos = {0: n, 1: self.pos+n, 2: self.size+n}[whence]
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size-self.pos
        n = min(n, self.size-self.pos)
        if n <= 0: return b''
        start = self.pos
        end = start+n-1
        response = self.session.get(URL, headers={'Range': f'bytes={start}-{end}'}, timeout=90)
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != n:
            raise ValueError(f'Invalid range response for {start}-{end}')
        self.pos += n
        return response.content


def extract(item):
    instance, archive_path = item
    # Each worker uses its own zip and connection, keeping seek state independent.
    with zipfile.ZipFile(RangeReader()) as archive:
        data = archive.read(archive_path)  # zipfile verifies CRC
    output = DEST / 'official_sim' / instance / Path(archive_path).name
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f'.{os.getpid()}.part')
    temporary.write_bytes(data)
    temporary.replace(output)
    return {'archive_member': archive_path, 'path': str(output.relative_to(ROOT)),
            'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all-instances', action='store_true', help='also fetch remaining simulation surfaces')
    args = parser.parse_args()
    catalog = json.loads((DEST/'models.json').read_text())
    jobs = []
    for name in CLASSES:
        for instance in (catalog[name] if args.all_instances else catalog[name][:1]):
            base = f'meshes/{name}/{instance}'
            types = ['sim/mesh.obj'] if args.all_instances else ['metadata.json', 'sim/mesh.obj']
            for typ in types:
                if not (DEST / 'official_sim' / instance / Path(typ).name).exists():
                    jobs.append((instance, f'{base}/{typ}'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        records = []
        for result in executor.map(extract, jobs):
            records.append(result)
            print(result['archive_member'], result['bytes'], flush=True)
    manifest_name = 'official_sim_extra_manifest.json' if args.all_instances else 'official_sim_manifest.json'
    (DEST/manifest_name).write_text(json.dumps({
        'archive_url': URL, 'files': records,
    }, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
