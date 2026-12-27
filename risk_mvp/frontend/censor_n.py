"""七件视觉资产复核。独立渲染，沿用 K 的问题和手指损伤等级，不改仿真资产。"""
import argparse
from contextlib import contextmanager
import csv
from pathlib import Path
import re
import shutil
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from risk_mvp import objects
from risk_mvp.frontend import censor_c as C, censor_k as K, dataset52 as D, phone15 as P

ROOT = Path('outputs/risk_mvp/censor_N')
BASE = Path('tmp-censor-K-results/censor_K')
OLD = Path('tmp-censor-results/censor_J/astra/photos')
PRL = ('ds_005_tomato_soup_can', 'ds_new_17', 'ds_new_18', 'ds_new_23')
BOWL, BOX, JELLY = 'ds_ext_008_plastic_bowl', 'ds_new_12', 'ds_new_30'
IDS = (*PRL, BOWL, BOX, JELLY)
# 餐盒沿用 scripts/render_52_equal_scale_v2.py 的展示色。果冻沿用原图的黄色。
DISPLAY_RGB = {BOX: (207, 224, 226), JELLY: (248, 228, 55)}


def source_image(xml):
    """视觉 geom -> material -> texture，忽略碰撞几何。"""
    tree = ET.parse(xml)
    geom = tree.find(".//worldbody//geom[@group='2'][@material]")
    material = tree.find(f"./asset/material[@name='{geom.attrib['material']}']")
    texture = tree.find(f"./asset/texture[@name='{material.attrib['texture']}']")
    return xml.parent / texture.attrib['file']


def solid_jelly(source, bbox, dest):
    mesh = trimesh.load(source, force='mesh')
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    # 防止再次选到视觉预览中的空壳，检查尺寸、闭合、贯穿孔和体积。
    _, _, transform, _, ok = P.choose_frame(mesh, bbox)
    mesh.apply_transform(transform)
    volume = float(mesh.volume * 1e6)
    if not ok or not mesh.is_volume or mesh.euler_number != 2 or not 200 < volume < 225:
        raise ValueError(f'请核对实心果冻网格：{source}, {volume:.2f} cm³, Euler={mesh.euler_number}')
    mesh.apply_translation([-mesh.bounds.mean(0)[0], -mesh.bounds.mean(0)[1], -mesh.bounds[0, 2]])
    D.plain(mesh, DISPLAY_RGB[JELLY])
    text, _ = trimesh.exchange.obj.export_obj(mesh, include_texture=True, return_texture=True,
                                              mtl_name='textured.mtl', digits=9)
    dest.write_text(text)
    return volume


def bind(obj, texture):
    # K 的 OBJ 有可用的 UV，直接更换副本的 MTL 和 PNG，不改顶点、UV、面或手性。
    text = obj.read_text()
    names = set(re.findall(r'^usemtl\s+(\S+)', text, re.M))
    if len(names) != 1 or 'mtllib textured.mtl' not in text:
        raise ValueError(f'{obj} 需要唯一材质和 textured.mtl')
    name = names.pop()
    obj.with_suffix('.mtl').write_text(f'newmtl {name}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd skin.png\n')
    if isinstance(texture, Path):
        shutil.copyfile(texture, obj.parent/'skin.png')
    else:
        Image.new('RGB', (8, 8), texture).save(obj.parent/'skin.png')


def verify_obj(oid, obj, bbox):
    mesh = trimesh.load(obj, force='mesh', process=False)
    image = getattr(getattr(mesh.visual, 'material', None), 'image', None)
    if image is None or min(image.size) <= 2:
        raise ValueError(f'{oid} 无有效纹理')
    rgb = np.asarray(image.convert('RGB'))
    if oid in PRL:
        uv = mesh.visual.uv
        if (uv is None or not np.isfinite(uv).all() or np.ptp(uv, axis=0).min() < .1 or
                min(image.size) < 128 or np.ptp(rgb, axis=2).max() < 35):
            raise ValueError(f'{oid} UV 或源图无效')
    ext = mesh.extents * 1000
    if P.size_error_mm(ext, bbox) > 1.:
        raise ValueError(f'{oid} 尺寸异常 {ext}，应为 {bbox}')
    return dict(texture_size=image.size, extent_mm=ext.round(2).tolist(), mesh_hash=K.digest(obj),
                skin_hash=K.digest(obj.parent/'skin.png'))


def prepare(root):
    catalog = D.all_objects()
    hashes = K.read(BASE/'inputs.json')
    files = K.read(Path('docs/dataset_44_genesis_adapted_v1.json'))['baseline_snapshot_file_hashes']
    source_hashes = {x['path']: x['sha256'] for x in files}
    audit = {}
    for oid in IDS:
        entry = catalog[oid]
        path = entry['record']['asset_paths']['path']
        source = P.resolve(path)
        obj = objects.mesh_path(oid, root/'assets')
        obj.parent.mkdir(parents=True, exist_ok=True)
        info = dict(source=path)
        if oid == JELLY:
            if K.digest(source) != source_hashes[path]:
                raise ValueError(f'实心模型与归档不符：{source}')
            info['volume_cm3'] = solid_jelly(source, entry['bbox_mm'], obj)
        else:
            original = objects.mesh_path(oid)
            if K.digest(original) != hashes[oid]:
                raise ValueError(f'与 K 的网格不符：{original}')
            shutil.copyfile(original, obj)
        if oid in PRL:
            texture = source_image(source)
            key = str(Path(path).with_name(texture.name))
            if K.digest(texture) != source_hashes[key]:
                raise ValueError(f'{oid} 原始贴图哈希不符')
            info['texture'] = key
        elif oid == BOWL:
            rgba = ET.parse(source).find('./asset/material').attrib['rgba']
            texture = tuple(round(255*float(v)) for v in rgba.split()[:3])
            info['source_rgb'] = texture
        else:
            texture = DISPLAY_RGB[oid]
            info['display_rgb'] = texture
        bind(obj, texture)
        info.update(verify_obj(oid, obj, entry['bbox_mm']))
        audit[oid] = info
    K.save(root/'assets.json', audit)


@contextmanager
def visual_assets(root):
    original = objects.mesh_path

    def path(oid, root_dir=None):
        if oid not in IDS:
            raise ValueError(f'非本次物体：{oid}')
        return original(oid, root/'assets')

    def check(ids):
        for oid in ids:
            if not path(oid).is_file():
                raise FileNotFoundError(path(oid))
    with patch.object(objects, 'mesh_path', path), patch.object(objects, 'download', check):
        yield


def check_photo(oid, path):
    """在实际四视图中找物体应有的颜色，排除灰色地板和阴影。"""
    with Image.open(path) as img:
        if img.size != (800, 600):
            raise ValueError(f'{oid} 四视图尺寸异常：{img.size}')
        r, g, b = np.asarray(img.convert('RGB'), dtype=np.int16).transpose(2, 0, 1)
    if oid == 'ds_new_17':
        mask = b - r > 25
    elif oid in PRL:
        mask = r - b > 25
    elif oid in (BOWL, BOX):
        mask = (g - r > (5 if oid == BOX else 20)) & (b - r > 6)
    else:
        mask = np.minimum(r, g) - b > 40
    counts = mask.reshape(2, 300, 2, 400).sum(axis=(1, 3)).ravel().tolist()
    if sum(x >= 100 for x in counts) < 2:
        raise ValueError(f'{oid} 四视图颜色未通过检查：{counts}')
    return counts


def render(root):
    (root/'render.json').unlink(missing_ok=True)
    prepare(root)
    with visual_assets(root):
        D.main(['astra', '--', 'render', '--objects', *IDS, '--out', str(root)])
    compare = Image.new('RGB', (800, len(IDS)*330), 'white')
    draw = ImageDraw.Draw(compare)
    for i, oid in enumerate(IDS):
        draw.text((8, 330*i+5), f'{oid}    K', fill='black')
        draw.text((408, 330*i+5), 'N', fill='black')
        for x, folder in [(0, OLD), (400, root/'photos')]:
            with Image.open(folder/f'{oid}.png') as image:
                compare.paste(image.resize((400, 300)), (x, 330*i+26))
    compare.save(root/'comparison.png')
    K.save(root/'render.json', photo_checks(root))


def photo_checks(root):
    checks = {}
    for oid in IDS:
        path = root/'photos'/f'{oid}.png'
        checks[oid] = dict(sha256=K.digest(path), pixels=check_photo(oid, path))
    return checks


def ask(root):
    from risk_mvp.astra_model import MODEL, EFFORT
    from risk_mvp.grasp import vlm_select

    checks = photo_checks(root)
    if checks != K.read(root/'render.json'):
        raise ValueError('送入模型的四视图与检查记录不符')
    private = root.parent/'censor_N_private'
    private.mkdir(parents=True, exist_ok=True)
    original = vlm_select.ask_json

    def cached(codex, flags, photo, prompt, *args, **kwargs):
        oid = photo.stem
        cache = private/f'{oid}.json'
        key = dict(model=MODEL, effort=EFFORT, prompt=prompt, sha256=checks[oid]['sha256'])
        if cache.exists():
            record = K.read(cache)
            if record['key'] != key:
                raise ValueError(f'{oid} 输入变化，不能复用原回答')
            return record['raw']
        raw = original(codex, flags, photo, prompt, *args, **kwargs)
        C.parse(raw)
        K.save(cache, dict(key=key, raw=raw))
        return raw

    # 原有模型检查、提示词、尺寸、输出 schema 和解析均由 censor ask 提供。
    with visual_assets(root), patch.object(vlm_select, 'ask_json', cached):
        D.main(['censor', 'ask', '--photos', str(root/'photos'), '--out', str(private), '--objects', *IDS])
    new = K.read(private/'grades.json')
    old = K.read(BASE/'grades.json')
    if set(new) != set(IDS) or set(old) != set(D.all_objects()):
        raise ValueError('七件新判断或 52 件原判断不完整')
    K.save(root/'grades_7.json', new)
    K.save(root/'grades.json', {**old, **new})
    K.save(root/'model.json', dict(model=MODEL, effort=EFFORT, prompt=C.PROMPT, photos=checks))
    fields = ('name', 'material', 'grade', 'confidence')
    with (root/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['object', 'split', *[f'{v}_{k}' for v in ('K', 'N') for k in fields]])
        for oid in IDS:
            split = 'train' if oid in D.split()['d52_train'] else 'test'
            w.writerow([oid, split, *[d[oid][k] for d in (old, new) for k in fields]])
            print(oid, old[oid], '->', new[oid])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('render', 'ask'))
    args = parser.parse_args()
    if args.stage == 'render':
        render(ROOT)
    else:
        ask(ROOT)
