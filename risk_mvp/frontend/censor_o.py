"""censor-O：52 件物体，名称、重量、正侧俯三视图，逐物体五级判断。"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from risk_mvp import objects
from risk_mvp.astra_model import EFFORT, MODEL
from risk_mvp.frontend import censor_k as K, censor_n as N, dataset52 as D
from risk_mvp.grasp.vlm_select import ask_json
from risk_mvp.vlm_query import codex_flags, preflight

OUT = Path('outputs/risk_mvp/censor_O')
REVIEW = Path('tmp-censor-N-results/censor_N_review')
LABELS = {1: '非常易碎', 2: '易碎', 3: '普通', 4: '较为坚固', 5: '非常坚固'}
SIDE = 384
PROMPT = """物体名称：{name}。重量：{grams} g。图片从左到右是同一物体的正视图、侧视图和俯视图。
请结合名称、重量、图片以及物体本身的物理特性，判断机器人用指尖夹持时，这件物体有多容易发生不可恢复的损伤。
只给整个物体一个等级。重量可以帮助判断结构和填充情况，重不等于耐压。可恢复的形变不算损伤。
1 非常易碎：轻微夹持就可能损坏，例如单片薯片、空蛋糕纸托。
2 易碎：轻夹通常没事，稍加力就可能损坏，例如草莓。
3 普通：能承受一般夹持，用力较大时可能损坏，例如苹果。
4 较为坚固：能承受较大的夹持力，例如洗护瓶。
5 非常坚固：正常指尖夹持很难损坏，例如金属文具盒、陶瓷马克杯。
只返回 JSON。grade 为 1 到 5 的整数，confidence 为你对这个等级的置信度，范围 0 到 1。"""
SCHEMA = dict(type='object', additionalProperties=False, required=['grade', 'confidence'],
              properties=dict(grade=dict(type='integer', enum=list(LABELS)),
                              confidence=dict(type='number', minimum=0, maximum=1)))


def inputs():
    items = D.all_objects()
    if len(items) != 52 or set(items) != set(K.read(REVIEW/'grades.json')):
        raise ValueError('物体清单与 N 不一致')
    return {o: dict(name='陶瓷马克杯' if o == 'ph_mug' else e['name'],
                    grams=round(float(e['mass_g']), 4)) for o, e in items.items()}


def meshes():
    # 只读视觉资产。N 修复七件，K 单独转换草莓，其他 44 件沿用原 OBJ。
    fixed = K.read(REVIEW/'assets.json')
    hashes = K.read(N.BASE/'inputs.json')
    for oid in inputs():
        if oid in N.IDS:
            path = objects.mesh_path(oid, N.ROOT/'assets')
            if K.digest(path.parent/'skin.png') != fixed[oid]['skin_hash']:
                raise ValueError(f'{oid} 与 N 的贴图不一致')
            expected = fixed[oid]['mesh_hash']
        else:
            path = objects.mesh_path(oid, K.OUT/'assets') if oid == K.BERRY else objects.mesh_path(oid)
            expected = hashes[oid]
        if K.digest(path) != expected:
            raise ValueError(f'{oid} 网格哈希不符')
        glb = path.with_name('render.glb')
        yield oid, glb if oid not in N.IDS and glb.exists() else path


def cameras(extents):
    # 以资产坐标系为准。俯视镜头的上方向为 +Y，避免与视线共线。
    x, y, z = extents
    for axis, up, width, depth in [
        ((0, -1, 0), (0, 0, 1), max(x, z), y),
        ((1, 0, 0), (0, 0, 1), max(y, z), x),
        ((0, 0, 1), (0, 1, 0), max(x, y), z),
    ]:
        dist = depth/2 + width/(2*.80*np.tan(np.deg2rad(15)))
        yield dict(pos=tuple(np.asarray(axis)*dist), lookat=(0., 0., 0.), up=up,
                   fov=30., res=(SIDE, SIDE), near=.001, GUI=False)


def render_one(gs, path):
    mesh = trimesh.load(path, force='mesh', process=False)
    scene = gs.Scene(show_viewer=False, vis_options=gs.options.VisOptions(
        background_color=(.9, .9, .9), ambient_light=(.5, .5, .5)))
    try:
        scene.add_entity(gs.morphs.Mesh(file=str(path), pos=tuple(-mesh.bounds.mean(0)),
                                        fixed=True, convexify=True, file_meshes_are_zup=True))
        cams = [scene.add_camera(**params) for params in cameras(mesh.extents)]
        scene.build()
        sheet = Image.new('RGB', (3*SIDE, SIDE))
        for i, cam in enumerate(cams):
            rgb = cam.render(rgb=True)[0]
            if hasattr(rgb, 'cpu'):
                rgb = rgb.cpu().numpy()
            sheet.paste(Image.fromarray(np.asarray(rgb)), (i*SIDE, 0))
        return sheet
    finally:
        scene.destroy()


def check_views(oid, image):
    if image.size != (3*SIDE, SIDE):
        raise ValueError(f'{oid} 应为三视图')
    a = np.asarray(image.convert('RGB'), dtype=np.int16)
    for i, v in enumerate(np.split(a, 3, axis=1)):
        if np.count_nonzero(np.abs(v-v[0, 0]).max(axis=2) > 8) < 100:
            raise ValueError(f'{oid} 第 {i+1} 个视角为空')
    if oid in N.IDS and np.count_nonzero(np.ptp(a, axis=2) > 10) < 150:
        raise ValueError(f'{oid} 修复后的颜色或纹理缺失')


def render(root):
    import genesis as gs
    sources = list(meshes())
    photos = root/'photos'
    photos.mkdir(parents=True, exist_ok=True)
    (root/'render.json').unlink(missing_ok=True)
    if not gs._initialized:
        gs.init(backend=gs.gpu, precision='32', logging_level='warning')
    records = {}
    for i, (oid, path) in enumerate(sources):
        if i % 13 == 0:
            panel = Image.new('RGB', (2*600, 7*226), 'white')
        image = render_one(gs, path)
        check_views(oid, image)
        file = photos/f'{oid}.png'
        image.save(file)
        records[oid] = K.digest(file)
        x, y = (i % 13) % 2 * 600, (i % 13)//2 * 226
        ImageDraw.Draw(panel).text((x+5, y+4), oid, fill='black')
        panel.paste(image.resize((588, 196)), (x+5, y+24))
        if i % 13 == 12:
            panel.save(root/f'check_{i//13+1}.png')
        print(i+1, oid, flush=True)
    K.save(root/'render.json', records)


def parse(raw):
    data = json.loads(raw[raw.find('{'):raw.rfind('}')+1])
    grade, conf = data['grade'], data['confidence']
    if type(grade) is not int or grade not in LABELS or type(conf) not in (int, float) or not 0 <= conf <= 1:
        raise ValueError('模型输出须为五级整数和 0 到 1 的置信度')
    return dict(grade=grade, confidence=float(conf))


def ask(root):
    items = inputs()
    photos = root/'photos'
    digests = {o: K.digest(photos/f'{o}.png') for o in items}
    if digests != K.read(root/'render.json'):
        raise ValueError('图片与渲染检查结果不符')
    K.freeze(root/'inputs.json', dict(model=MODEL, effort=EFFORT, prompt=PROMPT,
                                      objects=items, photos=digests))
    logs = root.parent/'censor_O_private'
    logs.mkdir(exist_ok=True)
    cache = root/'answers'
    cache.mkdir(exist_ok=True)
    codex = shutil.which('codex') or 'codex'
    flags = codex_flags(codex)
    preflight(codex, flags, MODEL, EFFORT, log=logs/'preflight.log')
    results = {}
    for oid, item in items.items():
        out = cache/f'{oid}.json'
        if not out.exists():
            raw = ask_json(codex, flags, photos/f'{oid}.png', PROMPT.format(**item), SCHEMA,
                           MODEL, EFFORT, 600, log=logs/f'{oid}.log')
            K.save(out, parse(raw))
        results[oid] = parse(out.read_text())
        print(oid, item['name'], results[oid], flush=True)
    K.save(root/'grades5.json', results)
    old = K.read(REVIEW/'grades.json')
    train = set(D.split()['d52_train'])
    with (root/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['object', 'name', 'grams', 'split', 'N_grade', 'N_confidence',
                         'O_grade', 'O_label', 'O_confidence'])
        for oid, r in results.items():
            writer.writerow([oid, items[oid]['name'], items[oid]['grams'], 'train' if oid in train else 'test',
                             old[oid]['grade'], old[oid]['confidence'], r['grade'], LABELS[r['grade']], r['confidence']])
    lines = []
    for group, ids in {**D.split(), 'all': items}.items():
        for label, subset in [('全部', ids), ('原 normal', [o for o in ids if old[o]['grade'] == 'normal'])]:
            counts = Counter(results[o]['grade'] for o in subset)
            lines.append(f'{group} {label} ({len(subset)})  ' +
                         '  '.join(f'{name} {counts[i]}' for i, name in LABELS.items()))
    (root/'summary.txt').write_text('\n'.join(lines)+'\n')
    print(*lines, sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('render', 'ask'))
    a = parser.parse_args()
    if a.stage == 'render':
        render(OUT)
    else:
        ask(OUT)
