#!/usr/bin/env python3
"""Offline manifest referencing isolated UV-corrected previews, preserving physical parameters."""
import copy,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'docs';old=json.loads((D/'dataset_52_damage_review_v2.json').read_text());rep=json.loads((R/'risk_mvp/assets/expansion_48/squash_uv_corrected_v1/manifest.json').read_text());by_id={x['id']:x for x in rep['objects']};new=copy.deepcopy(old);new.update(version='dataset_52_visual_corrected_v1',baseline='docs/dataset_52_damage_review_v2.json',status='52 个离线候选；18 个 Squash 视觉预览采用 UV 纠正副本；未接入仿真')
for x in new['objects']:
 if x['id'] in by_id:
  q=by_id[x['id']];assert x['geometry']['path']==q['original_decoded_glb'];x['geometry']['original_uncorrected_visual_glb']=x['geometry']['path'];x['geometry']['path']=q['corrected_glb'];x['geometry']['visual_texture_correction']='UV 纵轴翻转纠正；几何、面索引、尺寸与物理参数不变';x['geometry']['visual_texture_correction_manifest']='risk_mvp/assets/expansion_48/squash_uv_corrected_v1/manifest.json'
new['rules'].append('18 个 Squash 物体仅更换到独立修正贴图 UV 的视觉 GLB，几何、质量、摩擦、软体参数与损伤区间不变；旧版和运行时未修改。')
assert len(new['objects'])==52 and len(by_id)==18 and all(not x['enabled'] for x in new['objects']);assert all(x['damage_force_N']==y['damage_force_N'] and x['mass_g']==y['mass_g'] and x['reference_contact_friction']==y['reference_contact_friction'] for x,y in zip(new['objects'],old['objects']))
(D/'dataset_52_visual_corrected_v1.json').write_text(json.dumps(new,ensure_ascii=False,indent=2)+'\n');print('52 records, 18 UV-corrected preview paths, physical parameters unchanged')
