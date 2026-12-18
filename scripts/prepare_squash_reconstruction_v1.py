#!/usr/bin/env python3
"""Decode Squash preview GLBs for geometry inspection and Genesis preprocessing.

The official web previews use Draco and WebP. This writes textured GLBs without
Draco and also a merged, texture-free OBJ for mesh-quality inspection. These are
not tetrahedral meshes or simulation-validated assets.
"""
import hashlib
import io
import json
import struct
from pathlib import Path

import DracoPy
import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'risk_mvp/assets/expansion_48/squash_v1'


def glb_parts(path):
    raw = path.read_bytes()
    magic, version, total = struct.unpack_from('<4sII', raw)
    assert magic == b'glTF' and version == 2 and total == len(raw)
    n, typ = struct.unpack_from('<II', raw, 12)
    assert typ == 0x4e4f534a
    doc = json.loads(raw[20:20+n])
    m, typ = struct.unpack_from('<II', raw, 20+n)
    assert typ == 0x004e4942
    return doc, raw[28+n:28+n+m]


def view(doc, binary, index):
    b = doc['bufferViews'][index]
    start = b.get('byteOffset', 0)
    return binary[start:start+b['byteLength']]


def main():
    records = []
    out = DEST / 'prepared'
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted((DEST / 'models').glob('*.glb')):
        doc, binary = glb_parts(path)
        prim = doc['meshes'][0]['primitives'][0]
        extension = prim['extensions']['KHR_draco_mesh_compression']
        decoded = DracoPy.decode(view(doc, binary, extension['bufferView']))
        points = np.asarray(decoded.points, dtype=float)
        faces = np.asarray(decoded.faces)
        assert len(points) and len(faces) and np.isfinite(points).all()
        uv = np.asarray(decoded.tex_coord)
        texture_ref = doc['textures'][doc['materials'][prim['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]
        image_index = texture_ref.get('source', texture_ref.get('extensions', {}).get('EXT_texture_webp', {}).get('source'))
        image = Image.open(io.BytesIO(view(doc, binary, doc['images'][image_index]['bufferView']))).convert('RGB')
        visual = trimesh.visual.TextureVisuals(uv=uv, image=image)
        mesh = trimesh.Trimesh(vertices=points, faces=faces, visual=visual, process=False)
        glb_path = out / f'{path.stem}_decoded.glb'
        mesh.export(glb_path)
        solid = trimesh.Trimesh(vertices=points, faces=faces, process=True)
        obj_path = out / f'{path.stem}_surface.obj'
        solid.export(obj_path)
        records.append({'id': path.stem, 'source': str(path.relative_to(ROOT)),
                        'decoded_glb': str(glb_path.relative_to(ROOT)),
                        'surface_obj': str(obj_path.relative_to(ROOT)),
                        'bbox_mm': (1000 * solid.extents).round(3).tolist(),
                        'volume_cm3_signed': float(solid.volume * 1e6),
                        'watertight': bool(solid.is_watertight),
                        'winding_consistent': bool(solid.is_winding_consistent),
                        'faces': int(len(solid.faces)),
                        'decoded_sha256': hashlib.sha256(glb_path.read_bytes()).hexdigest()})
        print(path.stem, records[-1]['bbox_mm'], 'closed=', solid.is_watertight, flush=True)
    (DEST / 'geometry_report.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
