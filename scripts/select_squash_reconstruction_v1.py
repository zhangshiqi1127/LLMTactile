#!/usr/bin/env python3
"""Select one closed official mesh per class by closeness to class volume."""
import csv
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

import trimesh

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'risk_mvp/assets/expansion_48/squash_v1'
CLASSES = ['strawberry', 'peach', 'lemon', 'plum', 'banana', 'apple',
           'orange', 'kiwi', 'pear', 'tomato', 'eggplant', 'pepper']
BASE = 'https://cave.cs.columbia.edu/old/databases/squash/explore/models'


def main():
    catalog = json.loads((DEST/'models.json').read_text())
    data = {r['class_name']: r for r in csv.DictReader((DEST/'class_properties.csv').open())}
    result = []
    for name in CLASSES:
        target = float(data[name]['volume_cm3'])
        options = []
        for identifier in catalog[name]:
            path = DEST/'official_sim'/identifier/'mesh.obj'
            if not path.exists():
                raise FileNotFoundError(path)
            mesh = trimesh.load(path, force='mesh', process=True)
            volume = mesh.volume * 1e6
            if mesh.is_watertight and mesh.is_winding_consistent and volume > 0:
                options.append({'id': identifier, 'volume_cm3': volume,
                                'relative_error': abs(volume-target)/target,
                                'score': abs(math.log(volume/target)),
                                'bbox_mm': (mesh.extents * 1000).round(3).tolist()})
        if not options: raise RuntimeError(f'No valid closed scan for {name}')
        options.sort(key=lambda x: x['score'])
        choice = options[0]
        result.append({'class': name, 'source_class_volume_cm3': target,
                       'selected': choice, 'options': options,
                       'note': '按类别统计体积选择接近的扫描，不代表该实例的质量或其他物性已知。'})
        print(name, choice['id'], 'volume error', round(choice['relative_error']*100, 1), '%', flush=True)
    def get_preview(row):
        choice = row['selected']
        path = DEST/'models'/f"{choice['id']}.glb"
        if not path.exists():
            with urlopen(Request(f"{BASE}/{choice['id']}.glb", headers={'User-Agent':'tactile-genesis research'}), timeout=90) as response:
                content = response.read()
            if content[:4] != b'glTF': raise ValueError(f'Invalid GLB: {choice["id"]}')
            path.write_bytes(content)
        choice['preview_path'] = str(path.relative_to(ROOT))
        choice['preview_url'] = f"{BASE}/{choice['id']}.glb"
        choice['preview_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(get_preview, result))
    (DEST/'instance_selection.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
