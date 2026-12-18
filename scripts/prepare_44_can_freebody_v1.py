#!/usr/bin/env python3
"""Make a diagnostic free-root copy of the fixed-main SimSure can MJCF."""
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT/'risk_mvp/assets/dataset_44_snapshot_v1'
OUT = ROOT/'outputs/risk_mvp/dataset44_genesis_validation_v1_can_freebody'
manifest = json.loads((SNAP/'manifest.json').read_text())
item = next(x for x in manifest['objects'] if x['id'] == 'ext_007_empty_can')
src = SNAP/item['geometry_source_record']['path']
tree = ET.parse(src)
root = tree.getroot()
compiler = root.find('compiler')
for key in ('meshdir', 'texturedir'):
    compiler.set(key, str((src.parent/compiler.get(key, '')).resolve()))
body = root.find('./worldbody/body')
assert body.get('name') == 'base' and body.find('freejoint') is None
assert not any(j.get('type') == 'free' for j in body.findall('joint'))
body.insert(0, ET.Element('freejoint', {'name': 'diagnostic_free_root'}))
OUT.mkdir(parents=True, exist_ok=True)
dst = OUT/'model_freebody.xml'
tree.write(dst, encoding='unicode', xml_declaration=True)
item['geometry_source_record']['path'] = str(dst.resolve())
item['diagnostic_note'] = '仅为本轮测试在固定主部上新增自由关节，保留子关节和碰撞分解；原文件未改。'
(OUT/'diagnostic_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
print(dst)
